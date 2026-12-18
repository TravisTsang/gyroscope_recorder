package com.poc.gyrorecorder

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
 */
class WavRecorder {

    private var audioRecord: AudioRecord? = null
    private var thread: Thread? = null
    private var raf: RandomAccessFile? = null

    @Volatile private var running = false
    private var dataBytes = 0L

    var sampleRate: Int = 48000; private set
    var startTimestampNs: Long = -1L; private set

    fun start(sampleRate: Int, file: File): Boolean {
        if (running || audioRecord != null) return false // already started
        return try {
            startInternal(sampleRate, file)
        } catch (_: Exception) {
            running = false
            raf?.let { runCatching { it.close() } }
            raf = null
            audioRecord?.let { runCatching { it.release() } }
            audioRecord = null
            false
        }
    }

    private fun startInternal(sampleRate: Int, file: File): Boolean {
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
        raf = RandomAccessFile(file, "rw").also { writeWavHeader(it, sampleRate, 1, 16) }
        dataBytes = 0
        running = true
        audioRecord = rec

        // AudioRecord.getTimestamp() is void (AudioTrack's variant is the boolean
        // one), so validate via the returned fields instead of the call itself.
        val ts = AudioTimestamp()
        runCatching { rec.getTimestamp(ts) } // TIMEBASE_MONOTONIC ~ elapsedRealtimeNanos
        startTimestampNs = if (ts.framePosition > 0 && ts.nanoTime > 0) {
            ts.nanoTime - ts.framePosition * 1_000_000_000L / sampleRate
        } else {
            SystemClock.elapsedRealtimeNanos()
        }

        thread = Thread {
            val buf = ByteArray(8192)
            while (running) {
                val n = rec.read(buf, 0, buf.size)
                if (n > 0) {
                    synchronized(this) {
                        try {
                            raf?.write(buf, 0, n)
                            dataBytes += n
                        } catch (_: Exception) {
                        }
                    }
                } else if (n < 0) break
            }
        }.also { it.start() }
        return true
    }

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
        synchronized(this) {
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
        // Minimal canonical 44-byte WAV header; sizes patched in writeWavSizes().
        private fun writeWavHeader(raf: RandomAccessFile, sampleRate: Int, channels: Int, bitsPerSample: Int) {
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
            raf.seek(4); raf.writeIntLe((36 + dataBytes).toInt())
            raf.seek(40); raf.writeIntLe(dataBytes.toInt())
        }

        private fun RandomAccessFile.writeIntLe(v: Int) {
            write(v and 0xFF)
            write((v shr 8) and 0xFF)
            write((v shr 16) and 0xFF)
            write((v shr 24) and 0xFF)
        }

        private fun RandomAccessFile.writeShortLe(v: Int) {
            write(v and 0xFF)
            write((v shr 8) and 0xFF)
        }
    }
}
