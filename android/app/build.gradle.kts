plugins {
    id("com.android.application")
}

android {
    namespace = "ua.kerno.app"
    compileSdk = 36

    defaultConfig {
        applicationId = "ua.kerno.app"
        minSdk = 26
        // З targetSdk 37 доступ до локальної мережі потребує дозволу ACCESS_LOCAL_NETWORK під час роботи.
        targetSdk = 36
        versionCode = 2
        versionName = "0.2.0"
    }

    buildTypes {
        release {
            // APK ставлять напряму з комп'ютера, тож вистачає debug-ключа; у git ключів немає.
            signingConfig = signingConfigs.getByName("debug")
            isMinifyEnabled = false
        }
    }

    lint {
        // Перевірка лишається в `gradlew lint`, а збірка APK на повільному комп'ютері її не чекає.
        checkReleaseBuilds = false
    }
}

dependencies {
    testImplementation("junit:junit:4.13.2")
    // В android.jar для тестів org.json — лише заглушки.
    testImplementation("org.json:json:20250517")
}
