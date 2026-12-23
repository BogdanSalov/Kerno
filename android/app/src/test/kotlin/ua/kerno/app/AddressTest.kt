package ua.kerno.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class AddressTest {
    @Test
    fun acceptsWhatPeopleType() {
        assertEquals(Address("http://192.168.43.10:8080", null), Address.parse(" 192.168.43.10 "))
        assertEquals(Address("http://192.168.43.10:9000", null), Address.parse("192.168.43.10:9000"))
        assertEquals(Address("http://10.0.0.5:8080", "AB2C-D3EF"), Address.parse("http://10.0.0.5:8080/?token=AB2C-D3EF"))
        assertEquals(Address("http://laptop.local:8080", null), Address.parse("laptop.local"))
        assertEquals(Address("https://kerno.example.com", null), Address.parse("https://kerno.example.com/"))
        assertEquals(Address("https://kerno.example.com", "AB2C"), Address.parse("kerno.example.com/?token=AB2C"))
    }

    @Test
    fun refusesPlainHttpOutsideLocalNetwork() {
        for (bad in listOf("8.8.8.8", "http://example.com", "172.32.0.1", "", "ftp://10.0.0.1", "10.0.0.1 8080")) {
            assertThrows(bad, IllegalArgumentException::class.java) { Address.parse(bad) }
        }
    }

    @Test
    fun scansTheRestOfTheSubnet() {
        val hosts = Lan.neighbours(byteArrayOf(192.toByte(), 168.toByte(), 43, 1))
        assertEquals(253, hosts.size)
        assertTrue("192.168.43.254" in hosts && "192.168.43.1" !in hosts)
        val phone = byteArrayOf(192.toByte(), 168.toByte(), 43, 1)
        assertTrue(Lan.samePrefix(phone, byteArrayOf(192.toByte(), 168.toByte(), 43, 200.toByte()), 24))
        assertTrue(!Lan.samePrefix(phone, byteArrayOf(192.toByte(), 168.toByte(), 44, 1), 24))
    }

    @Test
    fun splitsCodeBlocks() {
        assertEquals(
            listOf(Block("Ось:", false), Block("fn main() {\n}", true, "rust"), Block("Готово.", false)),
            blocks("Ось:\n```rust\nfn main() {\n}\n```\n\nГотово."),
        )
    }
}
