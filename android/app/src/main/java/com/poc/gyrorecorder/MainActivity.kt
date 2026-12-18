package com.poc.gyrorecorder

import android.Manifest
import android.app.Activity
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.os.SystemClock
import android.view.WindowManager
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.TextView
import android.widget.Toast
import org.json.JSONObject
import java.io.BufferedWriter
import java.io.File
import java.io.FileWriter
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class MainActivity : Activity() {

    private lateinit var imu: ImuRecorder
    private val wav = WavRecorder(this)

    private lateinit var tvSensors: TextView
    private lateinit var tvStatus: TextView
    private lateinit var tvRates: TextView
    private lateinit var etLabel: EditText
    private lateinit var cbMic: CheckBox
    private lateinit var btnToggle: Button
    private lateinit var btnMark: Button
    private lateinit var btnExport: Button
    private lateinit var tvExport: TextView

    private var recording = false
    private var sessionDir: File? = null
    private var micEnabled = false
    private var sessionStartNs = 0L
    private var labelWriter: BufferedWriter? = null
    private var wakeLock: PowerManager.WakeLock? = null
    private var exportServer: SessionServer? = null

    private val uiHandler = Handler(Looper.getMainLooper())

    private val REQ_PERMS = 1001

    // Live measured event rates (Hz), polled every 500 ms while recording.
    private var prevAccel = 0L
    private var prevGyro = 0L
    private var labelCount = 0
    private val rateTicker = object : Runnable {
        override fun run() {
            if (!recording) return
            // Heartbeat: a wake lock can expire silently mid-session.
            wakeLock?.let { if (!it.isHeld) it.acquire(60 * 60 * 1000L) }
            val a = imu.accelCount
            val g = imu.gyroCount
            val accelHz = (a - prevAccel) * 2.0
            val gyroHz = (g - prevGyro) * 2.0
            prevAccel = a
            prevGyro = g
            tvRates.text = String.format(
                Locale.US, "accel ~%.0f Hz | gyro ~%.0f Hz | labels: %d",
                accelHz, gyroHz, labelCount
            )
            uiHandler.postDelayed(this, 500)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        imu = ImuRecorder(this)

        tvSensors = findViewById(R.id.tvSensors)
        tvStatus = findViewById(R.id.tvStatus)
        tvRates = findViewById(R.id.tvRates)
        etLabel = findViewById(R.id.etLabel)
        cbMic = findViewById(R.id.cbMic)
        btnToggle = findViewById(R.id.btnToggle)
        btnMark = findViewById(R.id.btnMark)
        btnExport = findViewById(R.id.btnExport)
        tvExport = findViewById(R.id.tvExport)

        tvSensors.text = buildString {
            append("accel: ").append(imu.accelerometer?.name ?: "MISSING").append('\n')
            append("gyro:  ").append(imu.gyroscope?.name ?: "MISSING")
        }

        btnToggle.setOnClickListener { if (recording) stopSession() else requestAndStart() }
        btnMark.setOnClickListener { mark() }
        btnExport.setOnClickListener { toggleExport() }
    }

    override fun onDestroy() {
        // Back-press / system destroy mid-recording: flush and close everything
        // BEFORE the framework tears the activity down.
        if (recording) stopSession()
        exportServer?.stop()
        exportServer = null
        super.onDestroy()
    }

    /** Validate/request the permissions needed for this session, then start. */
    private fun requestAndStart() {
        val needed = mutableListOf<String>()
        if (Build.VERSION.SDK_INT >= 31) {
            needed += Manifest.permission.HIGH_SAMPLING_RATE_SENSORS
        }
        if (cbMic.isChecked) needed += Manifest.permission.RECORD_AUDIO
        val missing = needed.filter {
            checkSelfPermission(it) != PackageManager.PERMISSION_GRANTED
        }
        if (missing.isEmpty()) {
            micEnabled = cbMic.isChecked
            startSession()
        } else {
            requestPermissions(missing.toTypedArray(), REQ_PERMS)
        }
    }

    /**
     * After the permission dialog: HIGH_SAMPLING_RATE_SENSORS only warns when
     * denied (rates fall back to ~200 Hz); mic permission is optional and just
     * disables ground-truth audio. Starts recording either way.
     */
    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode != REQ_PERMS) return
        val sensorsOk = if (Build.VERSION.SDK_INT >= 31) {
            val i = permissions.indexOf(Manifest.permission.HIGH_SAMPLING_RATE_SENSORS)
            i < 0 || grantResults[i] == PackageManager.PERMISSION_GRANTED
        } else true
        if (!sensorsOk) {
            toast("HIGH_SAMPLING_RATE_SENSORS denied — rates will cap at ~200 Hz")
        }
        micEnabled = cbMic.isChecked &&
            permissions.indexOf(Manifest.permission.RECORD_AUDIO).let {
                it >= 0 && grantResults[it] == PackageManager.PERMISSION_GRANTED
            }
        startSession()
    }

    /**
     * Create a fresh session folder, start the IMU (+ optional WAV) recorders,
     * acquire the wake lock and put the UI into "recording" state. Any failure
     * path tears down whatever was already started and deletes the orphan dir.
     */
    private fun startSession() {
        if (imu.accelerometer == null || imu.gyroscope == null) {
            toast("Uncalibrated sensors unavailable on this device")
            return
        }
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val base = getExternalFilesDir(null)
        if (base == null) {
            toast("External storage unavailable")
            return
        }
        // Two sessions within the same second must not collide on one folder.
        var dir = File(base, "sessions/session_$stamp")
        var k = 1
        while (dir.exists()) {
            k++
            dir = File(base, "sessions/session_${stamp}_$k")
        }
        if (!dir.mkdirs()) {
            toast("Could not create ${dir.absolutePath}")
            return
        }
        sessionDir = dir
        sessionStartNs = SystemClock.elapsedRealtimeNanos()
        if (!imu.start(dir)) {
            toast("Sensor registration failed")
            sessionDir = null
            dir.deleteRecursively() // don't leave an orphan empty session folder
            return
        }
        labelWriter = try {
            BufferedWriter(FileWriter(File(dir, "labels.csv"))).apply {
                write("t_ns,label\n")
            }
        } catch (e: Exception) {
            toast("Could not open labels.csv: ${e.message}")
            imu.stop() // release the just-registered listeners
            sessionDir = null
            dir.deleteRecursively()
            return
        }
        if (micEnabled) {
            val ok = wav.start(48000, File(dir, "audio.wav"))
            if (!ok) {
                toast("Mic init failed — continuing IMU-only")
                micEnabled = false
            }
        }

        recording = true
        prevAccel = 0
        prevGyro = 0
        labelCount = 0
        uiHandler.post(rateTicker)

        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        wakeLock = (getSystemService(POWER_SERVICE) as PowerManager)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "gyrorecorder:record")
            .also { it.acquire(60 * 60 * 1000L) }

        writeSessionJson(dir, sessionStartNs, running = true)
        btnToggle.text = "Stop recording"
        btnMark.isEnabled = true
        cbMic.isEnabled = false
        tvStatus.text = "Recording -> ${dir.absolutePath}\nmic ground truth: $micEnabled"
    }

    /** Stop all recorders, finalize files (WAV header, session.json), release UI state. */
    private fun stopSession() {
        recording = false
        uiHandler.removeCallbacks(rateTicker)

        val stats = imu.stop()
        if (micEnabled) wav.stop()

        labelWriter?.let { runCatching { it.flush(); it.close() } }
        labelWriter = null
        sessionDir?.let { writeSessionJson(it, sessionStartNs, running = false) }

        window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        wakeLock?.let { if (it.isHeld) it.release() }
        wakeLock = null

        btnToggle.text = "Start recording"
        btnMark.isEnabled = false
        cbMic.isEnabled = true
        tvRates.text = "rates: –"
        tvStatus.text = String.format(
            Locale.US,
            "Saved %s\naccel %d events (%.0f Hz) | gyro %d events (%.0f Hz)",
            sessionDir?.name, stats.accelCount, stats.accelRateHz,
            stats.gyroCount, stats.gyroRateHz
        )
        toast("Session saved: ${sessionDir?.name}")
        sessionDir = null
    }

    /**
     * Toggle the Wi-Fi export server. When running, the PC (same network)
     * opens the shown URL in a browser and downloads a ZIP of all sessions.
     * USB fallback: `adb forward tcp:<port> tcp:<port>` then localhost.
     */
    private fun toggleExport() {
        val current = exportServer
        if (current != null && current.isRunning) {
            current.stop()
            exportServer = null
            btnExport.text = "Export to PC (Wi-Fi)"
            tvExport.text = "Export: off"
            toast("Export server stopped")
            return
        }
        val base = getExternalFilesDir(null)
        if (base == null) {
            toast("External storage unavailable")
            return
        }
        val server = SessionServer(File(base, "sessions"))
        val port = server.start()
        if (port < 0) {
            toast("Could not open a network port for export")
            return
        }
        exportServer = server
        btnExport.text = "Stop export server"
        val ip = SessionServer.localIpv4()
        tvExport.text = if (ip != null) {
            "Export: http://$ip:$port/  (PC on same Wi-Fi)\n" +
                "USB: adb forward tcp:$port tcp:$port → http://localhost:$port/"
        } else {
            "Export: USB — run adb forward tcp:$port tcp:$port\n" +
                "then open http://localhost:$port/ on the PC"
        }
        toast("Open the export URL on your PC")
    }

    /** Stamp the current label text at "now" on the shared sensor clock. */
    private fun mark() {
        val lw = labelWriter ?: return
        // Commas would corrupt the labels.csv columns; normalize whitespace too.
        val label = etLabel.text.toString().trim().replace(Regex("[,\\s]+"), "-").ifBlank { "unlabeled" }
        val tNs = SystemClock.elapsedRealtimeNanos()
        try {
            lw.write("$tNs,$label\n")
            lw.flush()
            labelCount++
            toast("marked '$label' (#$labelCount)")
        } catch (e: Exception) {
            toast("mark failed: ${e.message}")
        }
    }

    /** (Re)write session.json; `running=true` at start, `false` at stop. */
    private fun writeSessionJson(dir: File, startNs: Long, running: Boolean) {
        val json = JSONObject()
            .put("session_id", dir.name)
            .put("device", "${Build.MANUFACTURER} ${Build.MODEL}")
            .put("sdk_int", Build.VERSION.SDK_INT)
            .put("high_sampling_granted",
                Build.VERSION.SDK_INT < 31 ||
                    checkSelfPermission(Manifest.permission.HIGH_SAMPLING_RATE_SENSORS) ==
                    PackageManager.PERMISSION_GRANTED)
            .put("sensor_clock", "elapsedRealtimeNanos")
            .put("mic_enabled", micEnabled)
            .put("mic_sample_rate", if (micEnabled) wav.sampleRate else 0)
            .put("mic_start_timestamp_ns", if (micEnabled) wav.startTimestampNs else -1L)
            .put("session_start_ns", startNs)
            .put("running", running)
        try {
            File(dir, "session.json").writeText(json.toString(2))
        } catch (_: Exception) {}
    }

    private fun toast(msg: String) =
        Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
}
