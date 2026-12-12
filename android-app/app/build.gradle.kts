import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

// Release signing (§13). The keystore and its passwords are machine-local and gitignored;
// without them `assembleRelease` still builds, it just produces an unsigned APK.
val keystoreProperties = Properties().apply {
    val file = rootProject.file("keystore.properties")
    if (file.exists()) file.inputStream().use { load(it) }
}
val hasReleaseKey = keystoreProperties.getProperty("storeFile") != null

android {
    namespace = "com.universalllm.app"
    compileSdk = 36
    buildToolsVersion = "36.0.0"
    ndkVersion = "29.0.14206865"

    defaultConfig {
        applicationId = "com.universalllm.app"
        minSdk = 28
        targetSdk = 36
        versionCode = 1
        versionName = "0.1.0"

        ndk {
            abiFilters += "arm64-v8a"
        }

        externalNativeBuild {
            cmake {
                // RelWithDebInfo would add -g and keep -O2; the CMakeLists forces
                // -O3 for Debug as required by BUILD_SPEC §4.
                arguments += listOf("-DLLAMA_CURL=OFF")

                // Experiment-only, machine-local prerequisites. Set these in the environment
                // (see VULKAN_EXPERIMENT.md) instead of hardcoding paths in the repo.
                // VULKAN_HEADERS_INCLUDE is consumed via CPATH; this is only the CMake package.
                System.getenv("SPIRV_HEADERS_DIR")?.takeIf { it.isNotBlank() }?.let {
                    arguments += "-DSPIRV-Headers_DIR=$it"
                }
                System.getenv("SPIRV_HEADERS_PREFIX")?.takeIf { it.isNotBlank() }?.let {
                    arguments += "-DCMAKE_PREFIX_PATH=$it"
                }
                System.getenv("CMAKE_MAKE_PROGRAM")?.takeIf { it.isNotBlank() }?.let {
                    arguments += "-DCMAKE_MAKE_PROGRAM=$it"
                }
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("../../core-native/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    buildTypes {
        debug {
            // Keep the native library optimised and symbol-stripped the same way
            // the release build is; M1 acceptance checks the debug APK's .so.
            isJniDebuggable = false
        }
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
            if (hasReleaseKey) {
                signingConfig = signingConfigs.create("release") {
                    storeFile = rootProject.file(keystoreProperties.getProperty("storeFile"))
                    storePassword = keystoreProperties.getProperty("storePassword")
                    keyAlias = keystoreProperties.getProperty("keyAlias")
                    keyPassword = keystoreProperties.getProperty("keyPassword")
                }
            }
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        buildConfig = true
        compose = true
    }

    packaging {
        jniLibs {
            // Turnip spike: libadrenotools requires legacy packaging so the hook .so
            // files are extracted into nativeLibraryDir where its namespace dlopen finds them.
            useLegacyPackaging = true
            // EXPERIMENT (Adreno OpenCL): the native build links against the
            // device's /vendor/lib64/libOpenCL.so (pulled to the build host).
            // AGP would otherwise copy that vendor library into the APK, where
            // its DT_NEEDED libcutils.so cannot resolve for an app. Keep it out
            // so the runtime loads the device's public libOpenCL.so instead.
            excludes += "**/libOpenCL.so"
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
    }
}

dependencies {
    // Friend's six Compose screens; engine remains the only loaded-model source of truth.
    val composeBom = platform("androidx.compose:compose-bom:2025.10.00")
    implementation(composeBom)
    androidTestImplementation(composeBom)
    implementation("androidx.activity:activity-compose:1.10.1")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")
    implementation("androidx.compose.runtime:runtime")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.9.0")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.9.0")

    // OkHttp is the spec's net layer (§8); coroutines are needed because the §7 contract
    // returns Flow, and to keep network/IO off the caller's thread.
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2")

    testImplementation("junit:junit:4.13.2")
    testImplementation(kotlin("test"))
    testImplementation("com.squareup.okhttp3:mockwebserver:4.12.0")
    testImplementation("org.jetbrains.kotlinx:kotlinx-coroutines-test:1.10.2")
}
