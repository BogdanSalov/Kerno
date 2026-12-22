package ua.kerno.app

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Test

class SpeedTest {
    @Test
    fun speedIsShownWhileWritingAndAfter() {
        val message = Message(false)
        message.live(JSONObject("""{"kind":"text","text":"П","tokens":1,"tokens_per_second":null}"""))
        assertEquals(0.0, message.speed, 0.0)
        message.live(JSONObject("""{"kind":"text","text":"Привіт","tokens":12,"tokens_per_second":2.96}"""))
        assertEquals("Привіт", message.text)
        assertEquals("3,0 ток/с · 12 токенів", message.speedLine())
        message.live(JSONObject("""{"kind":"stage","text":"Інструмент"}"""))
        assertEquals("", message.speedLine())

        message.chatReply(JSONObject("""{"reply":"ok","stats":{"generated_tokens":81,"millis":27300,"tokens_per_second":3.04}}"""))
        assertEquals("3,0 ток/с · 81 токен · 27 с", Message.fromJson(JSONObject(message.toJson().toString())).speedLine())
        // Старіший сервер швидкості не повідомляє.
        message.agentReply(JSONObject("""{"answer":"ok","generated_tokens":3,"millis":65000}"""))
        assertEquals("3 токени · 1 хв 5 с", message.speedLine())
    }
}
