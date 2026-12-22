package ua.kerno.app

import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import java.net.HttpURLConnection
import java.net.Inet4Address
import java.net.InetAddress
import java.net.NetworkInterface
import java.net.Proxy
import java.net.URL
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/** Локальна мережа телефона: через що підключатися й де шукати комп'ютер. */
class Lan(context: Context) {
    private val manager = context.getSystemService(ConnectivityManager::class.java)

    /**
     * Wi-Fi без інтернету не є основною мережею телефона, і звичайний запит пішов би через мобільні дані.
     * Тому запит прив'язується до мережі, в чиїй підмережі сервер. Власна точка доступу серед цих мереж
     * не числиться, але маршрут до її клієнтів система має завжди.
     */
    @Suppress("DEPRECATION")
    fun open(url: URL): HttpURLConnection {
        val ip = Address.ipv4(url.host)?.let { parts -> InetAddress.getByAddress(ByteArray(4) { parts[it].toByte() }) }
        if (ip != null) {
            for (network in manager.allNetworks) {
                val caps = manager.getNetworkCapabilities(network) ?: continue
                if (caps.hasTransport(NetworkCapabilities.TRANSPORT_CELLULAR) ||
                    caps.hasTransport(NetworkCapabilities.TRANSPORT_VPN)
                ) continue
                val links = manager.getLinkProperties(network)?.linkAddresses ?: continue
                if (links.any { it.address is Inet4Address && samePrefix(it.address.address, ip.address, it.prefixLength) }) {
                    return network.openConnection(url, Proxy.NO_PROXY) as HttpURLConnection
                }
            }
        }
        return url.openConnection(Proxy.NO_PROXY) as HttpURLConnection
    }

    /** Обходить підмережі телефона (Wi-Fi і власну точку доступу); `found` викликається з фонових потоків. */
    fun scan(ports: Set<Int>, found: (Hello) -> Unit) {
        val pool = Executors.newFixedThreadPool(64)
        for (host in hosts()) for (port in ports) pool.execute {
            runCatching { Client("http://$host:$port", null, ::open).hello(connectMs = 1_200, readMs = 3_000) }
                .onSuccess(found)
        }
        pool.shutdown()
        if (!pool.awaitTermination(25, TimeUnit.SECONDS)) pool.shutdownNow()
    }

    fun hosts(): List<String> = interfaces().flatMap { neighbours(it.address) }.distinct()

    fun connected() = interfaces().isNotEmpty()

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
