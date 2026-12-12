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
    private val wav = WavRecorder()

    private lateinit var tvSensors: TextView
    private lateinit var tvStatus: TextView
    private lateinit var tvRates: TextView
    private lateinit var etLabel: EditText
    private lateinit var cbMic: CheckBox
    private lateinit var btnToggle: Button
    private lateinit var btnMark: Button

    private var recording = false
    private var sessionDir: File? = null
    private var micEnabled = false
    private var labelWriter: BufferedWriter? = null
    private var wakeLock: PowerManager.WakeLock? = null

    private val uiHandler = Handler(Looper.getMainLooper())

    private val REQ_PERMS = 1001

    // Live measured event rates (Hz), polled every 500 ms while recording.
    private var prevAccel = 0L
    private var prevGyro = 0L
    private val rateTicker = object : Runnable {
        override fun run() {
            if (!recording) return
            val a = imu.accelCount
            val g = imu.gyroCount
            val accelHz = (a - prevAccel) * 2.0
            val gyroHz = (g - prevGyro) * 2.0
            prevAccel = a
            prevGyro = g
            tvRates.text = String.format(Locale.US, "accel ~%.0f Hz | gyro ~%.0f Hz", accelHz, gyroHz)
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

        tvSensors.text = buildString {
            append("accel: ").append(imu.accelerometer?.name ?: "MISSING").append('\n')
            append("gyro:  ").append(imu.gyroscope?.name ?: "MISSING")
        }

        btnToggle.setOnClickListener { if (recording) stopSession() else requestAndStart() }
        btnMark.setOnClickListener { mark() }
    }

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

    private fun startSession() {
        if (imu.accelerometer == null || imu.gyroscope == null) {
            toast("Uncalibrated sensors unavailable on this device")
            return
        }
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val dir = File(getExternalFilesDir(null), "sessions/session_$stamp")
        if (!dir.exists() && !dir.mkdirs()) {
            toast("Could not create ${dir.absolutePath}")
            return
        }
        sessionDir = dir
        labelWriter = BufferedWriter(FileWriter(File(dir, "labels.csv"))).apply {
            write("t_ns,label\n")
        }

        val sessionStartNs = SystemClock.elapsedRealtimeNanos()
        imu.start(dir)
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

    private fun stopSession() {
        recording = false
        uiHandler.removeCallbacks(rateTicker)

        val stats = imu.stop()
        if (micEnabled) wav.stop()

        labelWriter?.flush(); labelWriter?.close(); labelWriter = null
        sessionDir?.let { writeSessionJson(it, 0L, running = false) }

        window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        wakeLock?.let { if (it.isHeld) it.release() }
        wakeLock = null

        btnToggle.text = "Start recording"
        btnMark.isEnabled = false
        cbMic.isEnabled = true
        tvStatus.text = String.format(
            Locale.US,
            "Saved %s\naccel %d events (%.0f Hz) | gyro %d events (%.0f Hz)",
            sessionDir?.name, stats.accelCount, stats.accelRateHz,
            stats.gyroCount, stats.gyroRateHz
        )
        toast("Session saved: ${sessionDir?.name}")
        sessionDir = null
    }

    private fun mark() {
        val lw = labelWriter ?: return
        val label = etLabel.text.toString().trim().ifBlank { "unlabeled" }
        val tNs = SystemClock.elapsedRealtimeNanos()
        try {
            lw.write("$tNs,$label\n")
            lw.flush()
            toast("marked '$label'")
        } catch (e: Exception) {
            toast("mark failed: ${e.message}")
        }
    }

    private fun writeSessionJson(dir: File, sessionStartNs: Long, running: Boolean) {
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
            .put("session_start_ns", sessionStartNs)
            .put("running", running)
        try {
            File(dir, "session.json").writeText(json.toString(2))
        } catch (_: Exception) {}
    }

    private fun toast(msg: String) =
        Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
}
