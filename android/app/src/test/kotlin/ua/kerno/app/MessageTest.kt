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
    fun cutListsWhatTheServerRemembers() {
        fun user(text: String) = Message(true, text)
        val chat = Chat("1", "s").apply {
            messages += listOf(user("а"), Message(false), user("б"), Message(false),
                user("в"), Message(false).apply { error = "помилка"; replaces = listOf("старе") }, user("г"), Message(false))
        }
        assertEquals(listOf("старе"), Message.fromJson(JSONObject(chat.messages[5].toJson().toString())).replaces)
        assertEquals(listOf("б", "старе", "г"), chat.cut(2))
        assertEquals(2, chat.messages.size)
        // Модель почала відповідати: сервер уже забув замінене.
        val reply = Message(false).apply { replaces = listOf("б") }
        reply.live(JSONObject("""{"kind":"stage","text":"Читаю"}"""))
        assertEquals(1, reply.replaces.size)
        reply.live(JSONObject("""{"kind":"text","text":"Так"}"""))
        assertTrue(reply.replaces.isEmpty())
    }

    @Test
    fun photosStayWithTheirQuestion() {
        val message = Message(true, "Що на фото?").apply { photos = listOf("кіт.jpg") }
        assertEquals(listOf("кіт.jpg"), Message.fromJson(JSONObject(message.toJson().toString())).photos)
        assertTrue(Message.fromJson(JSONObject("""{"mine":true,"text":"а"}""")).photos.isEmpty())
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
