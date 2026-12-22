package ua.kerno.app

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class NoticeTest {
    private fun agent(status: String, answer: String = "") =
        Message(false).apply { agent = true; agentReply(JSONObject().put("status", status).put("answer", answer)) }

    @Test
    fun replyIsShownWithoutMarkdown() {
        val message = Message(false, "# Привіт\n\n**Ось** код:\n```rust\nfn main() {}\n```\nФункція `main` порожня.")
        assertEquals(Notice("Відповідь готова", "Привіт\nОсь код:\nfn main() {}\nФункція main порожня."), notice(message))
        assertEquals(401, plain("а".repeat(5_000)).length)
    }

    @Test
    fun agentNotices() {
        assertEquals(Notice("Агент завершив роботу", "Готово"), notice(agent("Answered", "Готово")))
        assertEquals(Notice("Агент зупинився", "ліміт кроків"), notice(agent("StepLimit")))
        val asks = agent("NeedsConfirmation").apply { pending = JSONObject().put("description", "Змінити src/lib.rs") }
        assertEquals(Notice("Kerno просить дозволу", "Змінити src/lib.rs"), notice(asks))
    }

    @Test
    fun errorsAreReportedButOwnStopIsNot() {
        assertEquals("Не вдалося отримати відповідь", notice(Message(false).apply { error = "Немає пам'яті" })?.title)
        assertNull(notice(Message(false).apply { error = "Зупинено" }))
        assertNull(notice(agent("Stopped")))
    }
}
