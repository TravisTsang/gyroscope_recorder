package com.poc.gyrorecorder

import java.io.BufferedOutputStream
import java.io.File
import java.io.OutputStream
import java.net.Inet4Address
import java.net.NetworkInterface
import java.net.ServerSocket
import java.net.Socket
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlin.concurrent.thread

/**
 * Tiny LAN HTTP server for pulling recorded sessions onto a PC without adb.
 * Started only on explicit user action (the "Export to PC" button) and stopped
 * when toggled off or the activity is destroyed.
 *
 * Endpoints:
 *   GET /                     HTML index (per-session zip links + download all)
 *   GET /sessions.zip         all sessions in one zip
 *   GET /session/<name>.zip   one session folder as a zip
 *
 * Responses are HTTP/1.0-style (no Content-Length, connection close delimits
 * the body) so zips can be streamed without buffering them on disk.
 */
class SessionServer(private val sessionsDir: File) {

    @Volatile private var running = false
    private var serverSocket: ServerSocket? = null
    private var worker: Thread? = null

    /** Current client connection (if any), closed by [stop] for a prompt exit. */
    @Volatile private var activeClient: Socket? = null

    /** Bound port of the running server, or -1 when not started. */
    var port: Int = -1
        private set

    val isRunning: Boolean get() = running

    /**
     * Bind and start the worker thread. Tries a fixed port first (stable URL
     * for bookmarks), then neighbours, then an ephemeral port.
     * @return the bound port, or -1 if no socket could be opened.
     */
    fun start(): Int {
        if (running) return port
        var socket: ServerSocket? = null
        for (p in intArrayOf(8765, 8766, 8767, 0)) {
            try {
                socket = ServerSocket(p)
                break
            } catch (_: Exception) {
                // Port busy: try the next candidate.
            }
        }
        val srv = socket ?: return -1
        port = srv.localPort
        running = true
        serverSocket = srv
        worker = thread(name = "session-server", isDaemon = true) {
            // srv.isClosed check: a stop()+start() must not revive this worker.
            while (running && !srv.isClosed) {
                try {
                    val client = srv.accept()
                    activeClient = client
                    try {
                        client.use { handle(it) }
                    } finally {
                        activeClient = null
                    }
                } catch (_: Exception) {
                    if (!running || srv.isClosed) break
                    // Transient accept error: brief pause so we never hot-spin.
                    runCatching { Thread.sleep(100) }
                }
            }
        }
        return port
    }

    /** Stop listening. Safe to call when not running or twice. */
    fun stop() {
        running = false
        // Close the in-flight client (if any) and the listener to unblock accept().
        runCatching { activeClient?.close() }
        activeClient = null
        runCatching { serverSocket?.close() }
        serverSocket = null
        val t = worker
        worker = null
        runCatching { t?.join(1000) }
    }

    private fun handle(client: Socket) {
        runCatching {
            client.soTimeout = 5000
            val requestLine = client.getInputStream().bufferedReader().readLine() ?: return
            // Request line looks like: "GET /session/foo.zip HTTP/1.1"
            val path = requestLine.split(" ").getOrNull(1)?.substringBefore('?') ?: return
            val out = BufferedOutputStream(client.getOutputStream())
            try {
                when {
                    path == "/" || path == "/index.html" -> sendIndex(out)
                    path == "/sessions.zip" -> sendZip(out, "sessions.zip", listSessions())
                    path.startsWith("/session/") && path.endsWith(".zip") -> {
                        val name = path.removePrefix("/session/").removeSuffix(".zip")
                        val dir = sessionsDir.listFiles()
                            ?.firstOrNull { it.isDirectory && it.name == name }
                        if (dir != null) sendZip(out, "$name.zip", listOf(dir))
                        else sendText(out, 404, "Not Found", "No such session")
                    }
                    else -> sendText(out, 404, "Not Found", "Not found")
                }
            } catch (_: Exception) {
                // Client disconnected or disk error: nothing useful to do.
            } finally {
                runCatching { out.flush() }
            }
        }
    }

    private fun listSessions(): List<File> =
        sessionsDir.listFiles()?.filter { it.isDirectory }?.sortedBy { it.name } ?: emptyList()

    private fun sendIndex(out: OutputStream) {
        val sessions = listSessions()
        val sb = StringBuilder()
        sb.append("<!doctype html><html><head><meta charset='utf-8'>")
        sb.append("<title>IMU Recorder sessions</title>")
        sb.append("<style>body{font-family:sans-serif;margin:2rem;line-height:1.5}")
        sb.append("code{background:#eee;padding:2px 6px}</style></head><body>")
        sb.append("<h1>IMU Recorder sessions</h1>")
        if (sessions.isEmpty()) {
            sb.append("<p>No sessions recorded yet.</p>")
        } else {
            sb.append("<p><a href='/sessions.zip'><b>Download all (${sessions.size} sessions) as ZIP</b></a></p>")
            sb.append("<ul>")
            for (s in sessions) {
                val sizeKb = s.walkTopDown().filter { it.isFile }.sumOf { it.length() } / 1024
                val name = escapeHtml(s.name)
                sb.append("<li><a href='/session/$name.zip'>$name</a> (${sizeKb} KB)</li>")
            }
            sb.append("</ul>")
        }
        sb.append("<p>Over USB you can also run ")
        sb.append("<code>adb pull /sdcard/Android/data/com.poc.gyrorecorder/files/sessions</code></p>")
        sb.append("</body></html>")
        val bytes = sb.toString().toByteArray(Charsets.UTF_8)
        out.write("HTTP/1.0 200 OK\r\n".toByteArray())
        out.write("Content-Type: text/html; charset=utf-8\r\n".toByteArray())
        out.write("Content-Length: ${bytes.size}\r\n\r\n".toByteArray())
        out.write(bytes)
    }

    private fun sendZip(out: OutputStream, downloadName: String, dirs: List<File>) {
        out.write("HTTP/1.0 200 OK\r\n".toByteArray())
        out.write("Content-Type: application/zip\r\n".toByteArray())
        out.write("Content-Disposition: attachment; filename=\"$downloadName\"\r\n\r\n".toByteArray())
        // Closing the ZipOutputStream also flushes the central directory and
        // closes `out`; the socket is closed by the caller's use {} block.
        ZipOutputStream(out).use { zos ->
            for (dir in dirs) {
                for (f in dir.walkTopDown()) {
                    if (!f.isFile) continue
                    zos.putNextEntry(ZipEntry("${dir.name}/${f.relativeTo(dir).path}"))
                    f.inputStream().use { it.copyTo(zos) }
                    zos.closeEntry()
                }
            }
        }
    }

    private fun sendText(out: OutputStream, code: Int, reason: String, body: String) {
        val bytes = body.toByteArray(Charsets.UTF_8)
        out.write("HTTP/1.0 $code $reason\r\n".toByteArray())
        out.write("Content-Type: text/plain; charset=utf-8\r\n".toByteArray())
        out.write("Content-Length: ${bytes.size}\r\n\r\n".toByteArray())
        out.write(bytes)
    }

    private fun escapeHtml(s: String): String = buildString {
        for (c in s) when (c) {
            '&' -> append("&amp;")
            '<' -> append("&lt;")
            '>' -> append("&gt;")
            '"' -> append("&quot;")
            else -> append(c)
        }
    }

    companion object {
        /** Best-guess LAN IPv4 address of this device, or null if offline. */
        fun localIpv4(): String? {
            val fallback = mutableListOf<String>()
            try {
                val nis = NetworkInterface.getNetworkInterfaces() ?: return null
                while (nis.hasMoreElements()) {
                    val ni = nis.nextElement()
                    if (!ni.isUp || ni.isLoopback) continue
                    val addrs = ni.inetAddresses
                    while (addrs.hasMoreElements()) {
                        val a = addrs.nextElement()
                        if (a is Inet4Address && !a.isLoopbackAddress) {
                            val host = a.hostAddress ?: continue
                            // Prefer private LAN ranges (192.168/10/172.16-31).
                            if (a.isSiteLocalAddress) return host
                            fallback += host
                        }
                    }
                }
            } catch (_: Exception) {
                // No network permission/interface: caller falls back to adb forward advice.
            }
            return fallback.firstOrNull()
        }
    }
}
