package ua.kerno.app

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Test

class ServerScreenTest {
    @Test
    fun showsOnlyWhatTheServerKnows() {
        val s = JSONObject("""{"model":"mamaylm-12b","replies":{"done":0,"speed":null}}""")
        val system = JSONObject("""{"cpu":null,"temp":61.6,"mem_total":17179869184,"mem_available":4294967296,"disk_total":0,"battery":null,"uptime":93600}""")
        assertEquals(
            listOf("Модель" to "mamaylm-12b", "Температура" to "62 °C", "Пам'ять" to "12,0 ГБ з 16,0 ГБ", "Комп'ютер увімкнено" to "1 дн 2 год"),
            ServerScreen.facts(s, system),
        )
        system.put("battery", JSONObject("""{"percent":43,"on_battery":true}"""))
        assertEquals("Батарея" to "43%, живлення немає", ServerScreen.facts(s, system)[3])
    }
}
