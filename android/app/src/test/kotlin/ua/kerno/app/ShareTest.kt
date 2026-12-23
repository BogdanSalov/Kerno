package ua.kerno.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ShareTest {
    @Test
    fun keepsPageTitleWithItsLink() {
        assertEquals("Новини\nhttps://a.ua/1", sharedText("Новини", " https://a.ua/1 "))
        assertEquals("Новини дня https://a.ua/1", sharedText("Новини", "Новини дня https://a.ua/1"))
        assertEquals("", sharedText("photo.jpg", ""))
    }

    @Test
    fun longTextGetsReadableFileName() {
        assertEquals("Договір 5 оренди.txt", textFileName("\nДоговір №5: оренди\nдалі"))
        assertEquals("Текст.txt", textFileName("***\nдалі"))
        assertTrue(textFileName("ї".repeat(5000)).toByteArray().size <= 200)
    }

    @Test
    fun spokenWordsFitAroundTheCursor() {
        assertEquals("Поясни код" to "", joinSpoken("", "поясни код", ""))
        assertEquals("Поясни код і тест" to "", joinSpoken("Поясни код", "і тест", ""))
        assertEquals("Готово. Далі" to " кроки", joinSpoken("Готово. ", "далі", "кроки"))
        assertEquals("Поясни код" to ", будь ласка", joinSpoken("Поясни ", "код", ", будь ласка"))
    }

    @Test
    fun recognizesUkrainianTags() {
        assertTrue(Dictation.knows(listOf("en-US", "uk-UA")))
        assertTrue(Dictation.knows(listOf("uk")))
        assertFalse(Dictation.knows(listOf("en-GB", "ukx")))
    }
}
