package ua.kerno.app

import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.net.HttpURLConnection
import java.net.ServerSocket
import java.util.concurrent.CopyOnWriteArrayList
import kotlin.concurrent.thread

class ClientTest {
    private val requests = CopyOnWriteArrayList<String>()
    private var socket: ServerSocket? = null

    /** Сервер, який на кожне з'єднання віддає наступну заготовлену відповідь і закриває його. */
    private fun serve(vararg replies: String): Client {
        val server = ServerSocket(0).also { socket = it }
        thread(isDaemon = true) {
            for (reply in replies) server.accept().use { s ->
                val input = s.getInputStream().bufferedReader()
                val head = generateSequence { input.readLine() }.takeWhile { it.isNotEmpty() }.toList()
                val length = head.firstOrNull { it.startsWith("Content-Length:", true) }?.substringAfter(':')?.trim()?.toInt() ?: 0
                val body = CharArray(length).also { var at = 0; while (at < length) at += input.read(it, at, length - at) }
                requests += (head + String(body)).joinToString("\n")
                s.getOutputStream().write(reply.toByteArray())
            }
        }
        return Client("http://127.0.0.1:${server.localPort}", "AB2C-D3EF") { it.openConnection() as HttpURLConnection }
    }

    private fun reply(body: String, status: String = "200 OK", type: String = "application/json") =
        "HTTP/1.1 $status\r\nContent-Type: $type\r\nConnection: close\r\n\r\n$body"

    private fun stream(vararg events: String) = reply(events.joinToString("") { "$it\n" }, type = Client.STREAM)

    @After
    fun close() { socket?.close() }

    @Test
    fun agentRejoinsItsTaskAfterConnectionLoss() {
        val client = serve(
            stream("""{"kind":"job","request_id":"r1"}""", """{"kind":"step","step":{"n":1}}"""),
            reply("""{"state":"active","request_id":"r1"}"""),
            stream("""{"kind":"heartbeat"}""", """{"kind":"step","step":{"n":1}}""", """{"kind":"result","result":{"answer":"готово"}}"""),
        )
        val seen = mutableListOf<String>()
        val result = client.runJob("u~c", "r1", true, "/api/agent", JSONObject().put("message", "x"), Call()) { seen += it.optString("kind") }
        assertEquals("готово", result.getString("answer"))
        assertEquals(listOf("job", "step", "stage", "step"), seen)
        assertEquals("завдання запущено один раз", 1, requests.count { it.startsWith("POST") })
        assertTrue(requests[1].startsWith("GET /api/agent/job?user_id=u%7Ec "))
        assertTrue(requests.all { "Authorization: Bearer AB2C-D3EF" in it })
    }

    @Test
    fun chatReplyIsPickedUpAfterTheAppReturns() {
        val client = serve(
            stream("""{"kind":"job","request_id":"r1","chat":true}""", """{"kind":"text","text":"Пів"}"""),
            reply("""{"state":"done","request_id":"r1","chat":true,"result":{"reply":"Пів відповіді"}}"""),
        )
        val result = client.runJob("u~c", "r1", false, "/api/chat", JSONObject().put("message", "x"), Call()) {}
        assertEquals("Пів відповіді", result.getString("reply"))
        assertTrue("\"request_id\":\"r1\"" in requests[0])
        assertEquals("модель відповідає один раз", 1, requests.count { it.startsWith("POST") })
    }

    @Test
    fun repositoryIsFollowedUntilItIsReady() {
        val client = serve(
            reply("""{"agent":false,"helper":null,"repo":{"url":"https://github.com/acme/app","task":null}}"""),
            reply("""{"pending":true,"message":"45%"}"""),
            reply("""{"name":"app","workspace":"app","repo":"acme/app","message":"Завантажено"}"""),
        )
        val route = client.route(JSONObject().put("message", "https://github.com/acme/app"))
        assertEquals(null, route.helper ?: route.task)
        val seen = mutableListOf<String>()
        val project = client.createProject(route.repo!!, update = { seen += it })
        assertEquals("app", project.getString("workspace"))
        assertEquals(listOf("45%"), seen)
        assertTrue("\"progress\":true" in requests[2])
    }

    @Test
    fun savedAgentTaskIsNotMistakenForAChatReply() {
        val client = serve(reply("""{"state":"saved","result":{"answer":"інше"}}"""))
        assertThrows(ServerError::class.java) { client.runJob("u~c", "r1", false, null, null, Call()) {} }
    }

    /** Телефон спав: сокет мовчить, хоча формально відкритий. */
    @Test
    fun silentConnectionIsReplacedWhenTheAppReturns() {
        val server = ServerSocket(0).also { socket = it }
        thread(isDaemon = true) {
            val silent = server.accept()
            silent.getOutputStream().write(stream("""{"kind":"job","request_id":"r1","chat":true}""").toByteArray())
            server.accept().use { s ->
                s.getInputStream().bufferedReader().let { r -> while (r.readLine().isNotEmpty()) Unit }
                s.getOutputStream().write(reply("""{"state":"done","request_id":"r1","result":{"reply":"готово"}}""").toByteArray())
            }
            silent.close()
        }
        val client = Client("http://127.0.0.1:${server.localPort}", null) { it.openConnection() as HttpURLConnection }
        val call = Call()
        val started = System.nanoTime()
        val result = client.runJob("u~c", "r1", false, "/api/chat", JSONObject(), call) {
            if (it.optString("kind") == "job") thread {
                Thread.sleep(200)
                call.heard = 0
                call.retryNow()
            }
        }
        assertEquals("готово", result.getString("reply"))
        assertTrue("не чекає 30 с тиші", System.nanoTime() - started < 10_000_000_000)
    }

    @Test
    fun anotherTaskOnTheServerIsNotMistakenForOurs() {
        val client = serve(reply("""{"state":"done","request_id":"other","result":{}}"""))
        assertThrows(ServerError::class.java) { client.runJob("u~c", "r1", true, null, null, Call()) {} }
    }

    @Test
    fun wrongCodeIsReported() {
        val client = serve(reply("""{"error":"неправильний код"}""", "401 Unauthorized"))
        val error = assertThrows(ServerError::class.java) { client.get("/api/info") }
        assertEquals(401, error.code)
        assertEquals("неправильний код", error.message)
    }

    @Test
    fun unreachableServerFailsAtOnce() {
        val client = serve()
        socket?.close()
        assertThrows(Unreachable::class.java) { client.runJob("u~c", "r1", true, "/api/agent", JSONObject(), Call()) {} }
    }

    @Test
    fun cancelInterruptsStream() {
        val server = ServerSocket(0).also { socket = it }
        thread(isDaemon = true) {
            val s = server.accept()
            s.getOutputStream().write(stream("""{"kind":"text","text":"а"}""").toByteArray())
            Thread.sleep(10_000)
        }
        val client = Client("http://127.0.0.1:${server.localPort}", null) { it.openConnection() as HttpURLConnection }
        val call = Call()
        assertThrows(Cancelled::class.java) {
            client.stream("/api/chat", JSONObject(), call) { thread { call.cancel() } }
        }
    }

    @Test
    fun codeIsNotSentWhileLookingForServers() {
        val client = serve(reply("""{"app":"kerno","name":"laptop","version":"0.1.0","auth":true}"""))
        assertEquals("laptop", client.hello().name)
        assertTrue("Authorization" !in requests.single())
    }

    @Test
    fun foreignServerIsNotKerno() {
        assertThrows(ServerError::class.java) { serve(reply("<html>router</html>")).hello() }
    }

    /** Приймає одне надсилання файлу: заголовок запиту, вміст і чи дійшов він до кінця. */
    private fun receiveFile(answer: String, check: (Client) -> Unit): Triple<String, ByteArray, Boolean> {
        val server = ServerSocket(0).also { socket = it }
        val body = java.io.ByteArrayOutputStream()
        var head = ""
        var whole = false
        val receiver = thread(isDaemon = true) {
            server.accept().use { s ->
                val input = s.getInputStream()
                fun line() = buildString { while (true) { val c = input.read(); if (c < 0 || c == 10) break; if (c != 13) append(c.toChar()) } }
                head = generateSequence { line() }.takeWhile { it.isNotEmpty() }.joinToString("\n")
                runCatching {
                    while (true) {
                        val size = line().toInt(16)
                        body.write(input.readNBytes(size))
                        line()
                        if (size == 0) break
                    }
                    whole = true
                    s.getOutputStream().write(reply(answer).toByteArray())
                }
            }
        }
        check(Client("http://127.0.0.1:${server.localPort}", "AB2C-D3EF") { it.openConnection() as HttpURLConnection })
        receiver.join(5_000)
        return Triple(head, body.toByteArray(), whole)
    }

    @Test
    fun fileIsSentByteForByte() {
        val bytes = ByteArray(200_000) { (it * 31).toByte() }
        val progress = mutableListOf<Long>()
        val (head, body, whole) = receiveFile("""{"name":"звіт (2).bin"}""") { client ->
            assertEquals("звіт (2).bin", client.upload("u", "звіт.bin", bytes.inputStream(), Call()) { progress += it })
        }
        assertTrue(head, head.startsWith("POST /api/files?user_id=u&name=%D0%B7%D0%B2%D1%96%D1%82.bin "))
        assertTrue("Authorization: Bearer AB2C-D3EF" in head)
        assertTrue(whole && body.contentEquals(bytes))
        assertEquals(200_000L, progress.last())
    }

    @Test
    fun brokenFileIsNotTakenForAShorterOne() {
        val broken = object : java.io.InputStream() {
            var left = 100_000
            override fun read() = if (left-- > 0) 1 else throw java.io.IOException("cloud")
            override fun read(b: ByteArray, off: Int, len: Int) = if (left > 0) minOf(len, left).also { left -= it } else throw java.io.IOException("cloud")
        }
        val (_, _, whole) = receiveFile("{}") { client ->
            val error = assertThrows(ServerError::class.java) { client.upload("u", "a", broken, Call()) {} }
            assertEquals("Файл не читається на телефоні", error.message)
        }
        assertTrue(!whole)
    }

    @Test
    fun leavingHomeSwitchesToTheInternetAddress() {
        val remote = serve(reply("""{"a":1}"""), reply("""{"a":2}""")).base
        val gone = ServerSocket(0).use { "http://127.0.0.1:${it.localPort}" }
        val moved = mutableListOf<String>()
        val client = Client(gone, "KEY") { it.openConnection() as HttpURLConnection }.apply {
            fallback = remote
            switched = { moved += it }
        }
        assertEquals(1, client.post("/api/x", JSONObject()).getInt("a"))
        assertEquals(2, client.get("/api/y").getInt("a"))
        assertEquals(listOf(remote), moved)
        assertEquals(2, requests.size)
        socket?.close()
        assertThrows(Unreachable::class.java) { client.get("/api/z") }
    }

    @Test
    fun codeIsExchangedForADeviceKey() {
        val client = serve(
            reply("""{"token":"KEY"}"""),
            reply("", "404 Not Found"),
            reply("""{"error":"Неправильний код"}""", "401 Unauthorized"),
        )
        assertEquals("KEY", client.register("Pixel"))
        assertTrue("Authorization: Bearer AB2C-D3EF" in requests[0] && "Pixel" in requests[0])
        assertEquals("старий сервер приймає сам код", "AB2C-D3EF", client.register("Pixel"))
        assertEquals(401, assertThrows(ServerError::class.java) { client.register("Pixel") }.code)
        assertTrue(Client.isCode("AB2C-D3EF") && !Client.isCode("K".repeat(32)))
    }
}
