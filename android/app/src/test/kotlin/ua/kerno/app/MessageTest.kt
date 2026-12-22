package ua.kerno.app

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MessageTest {
    private fun reply(status: String) = JSONObject("""{"run_id":"1-u","status":"$status","answer":"ok","resumable":true,
        "changed_files":["a.py"],"steps":[{"n":1,"tool":"plan","args":{"steps":["one","two"]}},{"n":2,"tool":"plan_step","args":{"done":1,"of":2}}]}""")

    @Test
    fun planFollowsTheSteps() {
        val message = Message(false).apply { agentReply(reply("Stopped")) }
        assertEquals(listOf("one" to true, "two" to false), message.plan())
        message.agentReply(reply("Answered"))
        assertTrue(message.plan().all { it.second })
    }

    @Test
    fun undoneTaskCannotBeContinuedAfterRestart() {
        val message = Message(false).apply { agentReply(reply("Stopped")) }
        assertEquals("a.py", Message.fromJson(JSONObject(message.toJson().toString())).changed.getString(0))
        message.undone()
        val saved = Message.fromJson(JSONObject(message.toJson().toString()))
        assertTrue(saved.undone)
        assertFalse(saved.resumable)
        assertEquals(0, saved.changed.length())
    }
}
