package ua.kerno.app

import android.content.Context
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import java.net.HttpURLConnection
import java.net.Inet4Address
import java.net.InetSocketAddress
import java.net.NetworkInterface
import java.net.Proxy
import java.net.Socket
import java.net.URL
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/** Локальна мережа телефона: через що підключатися й де шукати комп'ютер. */
class Lan(context: Context) {
    private val manager = context.getSystemService(ConnectivityManager::class.java)

    /**
     * Мережа, в чиїй підмережі лежить адреса. Wi-Fi без інтернету не є основною мережею телефона, тож
     * без явної прив'язки запит пішов би через мобільні дані. Власна точка доступу серед цих мереж
     * не числиться (null), але маршрут до її клієнтів система має завжди.
     */
    @Suppress("DEPRECATION")
    private fun networkFor(ip: ByteArray): Network? = manager.allNetworks.firstOrNull { network ->
        val caps = manager.getNetworkCapabilities(network)
        caps != null && !caps.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR) &&
            !caps.hasTransport(NetworkCapabilities.TRANSPORT_VPN) &&
            manager.getLinkProperties(network)?.linkAddresses.orEmpty()
                .any { it.address is Inet4Address && samePrefix(it.address.address, ip, it.prefixLength) }
    }

    fun open(url: URL): HttpURLConnection {
        val network = Address.ipv4(url.host)?.let { parts -> networkFor(ByteArray(4) { parts[it].toByte() }) }
        return (network?.openConnection(url, Proxy.NO_PROXY) ?: url.openConnection(Proxy.NO_PROXY)) as HttpURLConnection
    }

    /**
     * Обходить підмережі телефона (Wi-Fi і власну точку доступу); `found` викликається з фонових потоків.
     * Спершу лише перевіряє, чи відкритий порт. Якщо нічого не знайдено, другий прохід чекає довше:
     * комп'ютер із увімкненим енергозбереженням Wi-Fi може відповісти не одразу.
     */
    fun scan(ports: Set<Int>, found: (Hello) -> Unit) {
        val any = AtomicBoolean()
        for (timeout in listOf(1_000, 4_000)) {
            val pool = Executors.newFixedThreadPool(64)
            for (own in interfaces()) {
                val network = networkFor(own.address)
                for (host in neighbours(own.address)) for (port in ports) pool.execute {
                    runCatching {
                        (network?.socketFactory?.createSocket() ?: Socket()).use { it.connect(InetSocketAddress(host, port), timeout) }
                        Client("http://$host:$port", null, ::open).hello()
                    }.onSuccess {
                        any.set(true)
                        found(it)
                    }
                }
            }
            pool.shutdown()
            if (!pool.awaitTermination(30, TimeUnit.SECONDS)) pool.shutdownNow()
            if (any.get()) return
        }
    }

    /** Власні адреси телефона в локальних мережах. */
    fun networks(): Set<String> = interfaces().mapNotNull { it.hostAddress }.toSet()

    private fun interfaces(): List<Inet4Address> = runCatching {
        NetworkInterface.getNetworkInterfaces().toList()
            // Оператори теж роздають адреси 10.x, але в мобільній мережі комп'ютера немає.
            .filter { it.isUp && !it.isLoopback && !it.isPointToPoint && MOBILE.none(it.name::startsWith) }
            .flatMap { it.inetAddresses.toList() }
            .filterIsInstance<Inet4Address>()
            .filter { it.isSiteLocalAddress }
    }.getOrDefault(emptyList())

    companion object {
        private val MOBILE = listOf("rmnet", "ccmni", "pdp", "clat", "v4-", "tun", "dummy", "wwan")

        /** Решта адрес тієї ж /24. */
        fun neighbours(own: ByteArray): List<String> {
            val prefix = (0..2).joinToString(".") { (own[it].toInt() and 0xff).toString() }
            val self = own[3].toInt() and 0xff
            return (1..254).filter { it != self }.map { "$prefix.$it" }
        }

        fun samePrefix(a: ByteArray, b: ByteArray, bits: Int): Boolean = (0 until bits).all { i ->
            val mask = 0x80 shr (i % 8)
            (a[i / 8].toInt() and mask) == (b[i / 8].toInt() and mask)
        }
    }
}
