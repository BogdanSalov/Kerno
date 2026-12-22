package ua.kerno.app

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class WarningTest {
    @Test
    fun warningIsReadAndSaved() {
        val message = Message(false)
        message.chatReply(JSONObject("""{"reply":"fn main() {","warnings":["Обірвано","Не вмістилося"]}"""))
        assertEquals("Обірвано\nНе вмістилося", Message.fromJson(message.toJson()).warning)
        // Старіший сервер попереджень не надсилає.
        message.chatReply(JSONObject("""{"reply":"ok"}"""))
        assertNull(Message.fromJson(message.toJson()).warning)
    }
}
