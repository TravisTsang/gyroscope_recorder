package com.poc.gyrorecorder

import android.Manifest
import android.content.Context
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.AudioTimestamp
import android.media.MediaRecorder
import android.os.SystemClock
import java.io.File
import java.io.RandomAccessFile

/**
 * Optional ground-truth audio capture (16-bit PCM mono WAV) used ONLY to build
 * paired training data. The microphone-based path of this PoC can be deleted
 * entirely and the IMU pipeline still works.
 *
 * Start time is captured from AudioRecord.getTimestamp(TIMEBASE_MONOTONIC),
 * which shares the clock domain with sensor event timestamps, so WAV and CSV
 * samples line up to within a few ms.
 *
 * Requires RECORD_AUDIO; [start] checks the grant itself and returns false
 * when it is missing (so callers never hit a SecurityException).
 */
class WavRecorder(private val context: Context) {

    /** Guards [raf] and [dataBytes] between the reader thread and [stop]. */
    private val lock = Any()

    private var audioRecord: AudioRecord? = null
    private var thread: Thread? = null
    private var raf: RandomAccessFile? = null

    @Volatile private var running = false
    private var dataBytes = 0L

    /** Actual capture rate of the active/last session (Hz). */
    var sampleRate: Int = 48000; private set

    /** Clock-aligned start time of the WAV on the sensor clock (ns). */
    var startTimestampNs: Long = -1L; private set

    /**
     * Allocate [AudioRecord], create and header-initialize [file], and start the
     * background reader thread. Never throws: returns false if the mic is
     * unavailable/busy or already running. Call [stop] to finalize the file.
     */
    fun start(sampleRate: Int, file: File): Boolean {
        if (running || audioRecord != null) return false // already started
        return try {
            startInternal(sampleRate, file)
        } catch (_: Exception) {
            running = false
            val hadFile = raf != null
            raf?.let { runCatching { it.close() } }
            raf = null
            audioRecord?.let { runCatching { it.release() } }
            audioRecord = null
            // Don't leave a header-only WAV behind: downstream code must see
            // this session as "no audio", not as a broken audio file.
            if (hadFile) runCatching { file.delete() }
            false
        }
    }

    /** Work part of [start]: validate the recorder, open the file, spawn reader. */
    private fun startInternal(sampleRate: Int, file: File): Boolean {
        // Explicit runtime-permission guard: AudioRecord requires RECORD_AUDIO,
        // and the grant may have been revoked since the Activity checked it.
        if (context.checkSelfPermission(Manifest.permission.RECORD_AUDIO) !=
            PackageManager.PERMISSION_GRANTED) {
            return false
        }
        val channelMask = AudioFormat.CHANNEL_IN_MONO
        val format = AudioFormat.ENCODING_PCM_16BIT
        val minBuf = AudioRecord.getMinBufferSize(sampleRate, channelMask, format)
        if (minBuf <= 0) return false
        // Buffer >= 1 second of 16-bit mono (2 bytes/sample), but at least 4x the minimum.
        val bufSize = maxOf(minBuf * 4, sampleRate * 2)
        val rec = AudioRecord(
            MediaRecorder.AudioSource.MIC, sampleRate, channelMask, format, bufSize
        )
        if (rec.state != AudioRecord.STATE_INITIALIZED) {
            rec.release()
            return false
        }

        rec.startRecording()
        // startRecording() can silently fail (e.g. permission revoked); verify.
        if (rec.recordingState != AudioRecord.RECORDSTATE_RECORDING) {
            rec.release()
            return false
        }

        this.sampleRate = sampleRate
        raf = RandomAccessFile(file, "rw").also { writeWavHeader(it, sampleRate) }
        dataBytes = 0
        running = true
        audioRecord = rec

        // Validate via the returned fields rather than the call's result:
        // ts.framePosition / ts.nanoTime stay 0 if no timestamp was available.
        val ts = AudioTimestamp()
        runCatching { rec.getTimestamp(ts, AudioTimestamp.TIMEBASE_MONOTONIC) }
        startTimestampNs = if (ts.framePosition > 0 && ts.nanoTime > 0) {
            ts.nanoTime - ts.framePosition * 1_000_000_000L / sampleRate
        } else {
            SystemClock.elapsedRealtimeNanos()
        }

        thread = Thread {
            val buf = ByteArray(8192)
            while (running) {
                val n = rec.read(buf, 0, buf.size)
                // n <= 0: error, or stop() unblocked a pending read -> exit.
                if (n <= 0) break
                synchronized(lock) {
                    try {
                        raf?.write(buf, 0, n)
                        dataBytes += n
                    } catch (_: Exception) {
                        // Storage full/gone: stop reading instead of silently
                        // discarding audio forever. stop() still patches the
                        // header with what was written so far.
                        running = false
                    }
                }
            }
        }.also { it.start() }
        return true
    }

    /**
     * Stop the capture thread, release the recorder, and patch the WAV header
     * with the final data sizes. Safe to call when not recording or twice.
     */
    fun stop() {
        if (!running && audioRecord == null) return
        running = false
        // rec.stop() first: it unblocks a reader thread waiting inside rec.read().
        audioRecord?.let { rec -> runCatching { rec.stop() } }
        thread?.let { t -> runCatching { t.join(2000) } }
        thread = null
        audioRecord?.let { rec -> runCatching { rec.release() } }
        audioRecord = null
        // Same lock the reader thread uses for writes, so the header patch and
        // close can never interleave with a pending read() write.
        synchronized(lock) {
            raf?.let { file ->
                runCatching {
                    writeWavSizes(file, dataBytes)
                    file.close()
                }
            }
            raf = null
        }
    }

    companion object {
        // Minimal canonical 44-byte WAV header (16-bit PCM mono); sizes patched
        // in writeWavSizes().
        private fun writeWavHeader(raf: RandomAccessFile, sampleRate: Int) {
            val channels = 1
            val bitsPerSample = 16
            val byteRate = sampleRate * channels * bitsPerSample / 8
            val blockAlign = channels * bitsPerSample / 8
            raf.seek(0)
            raf.writeBytes("RIFF"); raf.writeIntLe(0)
            raf.writeBytes("WAVE")
            raf.writeBytes("fmt "); raf.writeIntLe(16)
            raf.writeShortLe(1) // PCM
            raf.writeShortLe(channels)
            raf.writeIntLe(sampleRate)
            raf.writeIntLe(byteRate)
            raf.writeShortLe(blockAlign)
            raf.writeShortLe(bitsPerSample)
            raf.writeBytes("data"); raf.writeIntLe(0)
        }

        private fun writeWavSizes(raf: RandomAccessFile, dataBytes: Long) {
            // WAV header sizes are 32-bit; clamp so very long recordings yield
            // a truncated-but-valid header instead of a negative size.
            val data = dataBytes.coerceAtMost(Int.MAX_VALUE - 36L).toInt()
            raf.seek(4); raf.writeIntLe(36 + data)
            raf.seek(40); raf.writeIntLe(data)
        }

        /** Little-endian 32-bit write (WAV headers are little-endian). */
        private fun RandomAccessFile.writeIntLe(v: Int) {
            write(v and 0xFF)
            write((v shr 8) and 0xFF)
            write((v shr 16) and 0xFF)
            write((v shr 24) and 0xFF)
        }

        /** Little-endian 16-bit write. */
        private fun RandomAccessFile.writeShortLe(v: Int) {
            write(v and 0xFF)
            write((v shr 8) and 0xFF)
        }
    }
}
