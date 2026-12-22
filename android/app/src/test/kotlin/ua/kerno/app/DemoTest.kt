package ua.kerno.app

import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

class DemoTest {
    private val client = Client(Demo.BASE, null, Demo::open)

    @Before fun fast() { Demo.pace = 0 }
    @After fun normal() { Demo.pace = 1 }

    private fun agent(path: String, user: String, body: JSONObject = JSONObject(), update: (JSONObject) -> Unit = {}): Message {
        val reply = client.runJob(user, "r", true, path, body.put("user_id", user), Call(), update)
        return Message(false).apply { agent = true; agentReply(reply) }
    }

    @Test
    fun chatStreamsText() {
        assertEquals(Demo.NAME, client.hello().name)
        val seen = mutableListOf<String>()
        val r = client.stream("/api/chat", JSONObject().put("user_id", "chat"), Call()) { seen += it.optString("text") }
        assertTrue(seen.size > 5)
        assertEquals(seen.last(), r.getString("reply"))
    }

    @Test
    fun kernoDecidesWhoAnswers() {
        assertEquals("test_diagnosis", client.route(JSONObject().put("message", "Виправ тест")).helper)
        assertEquals(null, client.route(JSONObject().put("message", "Привіт!")).helper)
    }

    @Test
    fun projectsAreChosenByName() {
        val created = client.createProject("Мій сайт").getString("workspace")
        assertTrue(Project(created, "Мій сайт") in client.projects())
        assertEquals("app", Chat("1", "s").apply { workspace = "/home/me/app/" }.project)
        assertEquals("", Chat("1", "s").project)
    }

    @Test
    fun agentAsksBeforeEditing() {
        val waiting = agent("/api/agent", "ask")
        assertEquals(3, waiting.steps.length())
        assertTrue(waiting.pending!!.getString("description").contains("src/lib.rs"))
        val yes = agent("/api/agent/confirm", "ask", JSONObject().put("approve", true))
        assertTrue("тест проходить" in yes.text && yes.pending == null)
        val no = agent("/api/agent/confirm", "ask", JSONObject().put("approve", false))
        assertTrue("не змінюю" in no.text)
    }

    @Test
    fun stoppedTaskResumesFromTheSameStep() {
        val stopped = agent("/api/agent", "stop") {
            if (it.optString("kind") == "step") client.post("/api/agent/stop", JSONObject().put("user_id", "stop"))
        }
        assertEquals("Stopped", stopped.status)
        assertTrue(stopped.resumable)
        assertEquals(1, stopped.steps.length())
        val resumed = agent("/api/agent/resume", "stop")
        assertFalse(resumed.resumable)
        assertEquals(3, resumed.steps.length())
    }

    @Test
    fun demoAddressCannotBeTyped() {
        assertThrows(IllegalArgumentException::class.java) { Address.parse(Demo.BASE) }
    }

    @Test
    fun filesAreListedAndRemoved() {
        assertEquals("a b.pdf", client.upload("u", "a b.pdf", ByteArray(3_000).inputStream(), Call()) {})
        assertEquals(listOf("a b.pdf" to 3_000L), client.files("u").map { it.getString("name") to it.getLong("size") })
        client.removeFile("u", "a b.pdf")
        assertTrue(client.files("u").isEmpty())
    }
}
