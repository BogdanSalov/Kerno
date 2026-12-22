package ua.kerno.app

import java.net.URI

const val DEFAULT_PORT = 8080

/** Адреса сервера з поля вводу або з посилання `http://ip:порт/?token=КОД` чи `https://домен/?token=КОД`. */
data class Address(val base: String, val token: String?) {
    companion object {
        /** Кидає [IllegalArgumentException] з текстом для користувача. */
        fun parse(input: String): Address {
            val text = input.trim()
            require(text.isNotEmpty()) { "Введіть адресу, наприклад 192.168.43.10 або kerno.example.com" }
            val uri = runCatching {
                if ("://" in text) return@runCatching URI(text)
                val local = URI("http://$text")
                // Ім'я в інтернеті без порту: такий сервер працює лише через https.
                if (local.host == null || local.port > 0 || isLocal(local.host) || ipv4(local.host) != null) local else URI("https://$text")
            }.getOrNull()
            val host = uri?.host
            require(uri != null && host != null && uri.scheme.lowercase() in listOf("http", "https")) {
                "Не схоже на адресу. Приклад: 192.168.43.10:8080"
            }
            val scheme = uri.scheme.lowercase()
            // Код доступу й розмови не мають іти відкритим текстом через інтернет.
            require(scheme == "https" || isLocal(host)) {
                "Без https можна підключитися лише до комп'ютера в локальній мережі"
            }
            val port = if (uri.port > 0) uri.port else if (scheme == "http") DEFAULT_PORT else -1
            val token = uri.rawQuery?.split('&')?.firstOrNull { it.startsWith("token=") }
                ?.removePrefix("token=")?.takeIf { it.isNotBlank() }
            return Address("$scheme://$host" + if (port > 0) ":$port" else "", token)
        }

        private fun isLocal(host: String): Boolean {
            ipv4(host)?.let { ip ->
                val (a, b) = ip
                return a == 10 || a == 127 || (a == 172 && b in 16..31) || (a == 192 && b == 168) ||
                    (a == 169 && b == 254) || (a == 100 && b in 64..127)
            }
            val name = host.lowercase()
            if (name.startsWith("[")) {
                val ip = name.trim('[', ']')
                return ip == "::1" || ip.startsWith("fc") || ip.startsWith("fd") || ip.startsWith("fe80")
            }
            return '.' !in name || listOf(".local", ".lan", ".home", ".internal", ".home.arpa").any(name::endsWith)
        }

        fun ipv4(host: String): List<Int>? =
            host.split('.').map { it.toIntOrNull() ?: return null }.takeIf { it.size == 4 && it.all { n -> n in 0..255 } }
    }
}
