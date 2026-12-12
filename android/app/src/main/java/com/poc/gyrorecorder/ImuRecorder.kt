package com.poc.gyrorecorder

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import java.io.BufferedWriter
import java.io.File
import java.io.FileWriter

/**
 * Streams TYPE_ACCELEROMETER_UNCALIBRATED + TYPE_GYROSCOPE_UNCALIBRATED at
 * SENSOR_DELAY_FASTEST into two CSV files (one per sensor, so the 6 axes stay
 * independently timestamped -> interleaving doubles temporal resolution).
 *
 * event.timestamp is on the same monotonic clock as
 * SystemClock.elapsedRealtimeNanos(), so labels and mic start times recorded in
 * that clock align with sensor samples directly.
 *
 * CSV formats:
 *   accel.csv: t_ns,ax,ay,az           (uncalibrated values[0..2], bias dropped)
 *   gyro.csv:  t_ns,gx,gy,gz           (uncalibrated values[0..2], drift estimate dropped)
 */
class ImuRecorder(context: Context) : SensorEventListener {

    private val sensorManager =
        context.getSystemService(Context.SENSOR_SERVICE) as SensorManager

    val accelerometer: Sensor? =
        sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER_UNCALIBRATED)
    val gyroscope: Sensor? =
        sensorManager.getDefaultSensor(Sensor.TYPE_GYROSCOPE_UNCALIBRATED)

    private var accelWriter: BufferedWriter? = null
    private var gyroWriter: BufferedWriter? = null

    @Volatile var firstTimestampNs: Long = -1L; private set
    @Volatile var lastTimestampNs: Long = -1L; private set
    @Volatile var accelCount: Long = 0L; private set
    @Volatile var gyroCount: Long = 0L; private set

    private val lock = Any()

    fun start(dir: File) {
        accelWriter = BufferedWriter(FileWriter(File(dir, "accel.csv"))).apply {
            write("t_ns,ax,ay,az\n")
        }
        gyroWriter = BufferedWriter(FileWriter(File(dir, "gyro.csv"))).apply {
            write("t_ns,gx,gy,gz\n")
        }
        firstTimestampNs = -1L
        lastTimestampNs = -1L
        accelCount = 0L
        gyroCount = 0L
        // SENSOR_DELAY_FASTEST + HIGH_SAMPLING_RATE_SENSORS (API 31+) => up to ~1000 Hz.
        accelerometer?.let { sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_FASTEST) }
        gyroscope?.let { sensorManager.registerListener(this, it, SensorManager.SENSOR_DELAY_FASTEST) }
    }

    override fun onSensorChanged(event: SensorEvent) {
        val t = event.timestamp
        synchronized(lock) {
            if (firstTimestampNs < 0) firstTimestampNs = t
            lastTimestampNs = t
            when (event.sensor.type) {
                Sensor.TYPE_ACCELEROMETER_UNCALIBRATED -> {
                    val w = accelWriter ?: return
                    val v = event.values
                    w.write(t.toString())
                    for (i in 0..2) w.write("," + v[i].toString())
                    w.write("\n")
                    accelCount++
                    if (accelCount % 500L == 0L) w.flush()
                }
                Sensor.TYPE_GYROSCOPE_UNCALIBRATED -> {
                    val w = gyroWriter ?: return
                    val v = event.values
                    w.write(t.toString())
                    for (i in 0..2) w.write("," + v[i].toString())
                    w.write("\n")
                    gyroCount++
                    if (gyroCount % 500L == 0L) w.flush()
                }
            }
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit

    fun stop(): ImuStats {
        sensorManager.unregisterListener(this)
        synchronized(lock) {
            accelWriter?.flush(); accelWriter?.close(); accelWriter = null
            gyroWriter?.flush(); gyroWriter?.close(); gyroWriter = null
        }
        val spanSec = if (firstTimestampNs in 1 until lastTimestampNs)
            (lastTimestampNs - firstTimestampNs) / 1e9 else 0.0
        return ImuStats(
            accelCount = accelCount,
            gyroCount = gyroCount,
            durationSec = spanSec,
            accelRateHz = if (spanSec > 0) accelCount / spanSec else 0.0,
            gyroRateHz = if (spanSec > 0) gyroCount / spanSec else 0.0,
            firstTimestampNs = firstTimestampNs,
            lastTimestampNs = lastTimestampNs
        )
    }
}

data class ImuStats(
    val accelCount: Long,
    val gyroCount: Long,
    val durationSec: Double,
    val accelRateHz: Double,
    val gyroRateHz: Double,
    val firstTimestampNs: Long,
    val lastTimestampNs: Long
)
