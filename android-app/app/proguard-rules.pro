# Keep the JNI surface when R8 is enabled (BUILD_SPEC §15).
-keepclasseswithmembernames class * {
    native <methods>;
}
-keep class com.universalllm.app.Native { *; }
