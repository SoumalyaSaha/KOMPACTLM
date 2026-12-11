package com.universalllm.app.engine.hf

import com.universalllm.app.engine.Json
import com.universalllm.app.engine.gguf.GgufInfo
import com.universalllm.app.engine.gguf.GgufInspector
import com.universalllm.app.engine.gguf.GgufParser
import com.universalllm.app.engine.gguf.ParseResult
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.concurrent.TimeUnit
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import okhttp3.HttpUrl
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response

/**
 * Hugging Face networking (BUILD_SPEC §8). OkHttp, as specified.
 *
 * Only three things happen here: build a URL, call the API, and map failures to actionable
 * errors. Every payload is parsed by [HfParsing] so host tests can cover the shapes.
 *
 * Inference never touches this class; if the network is gone the engine still loads and chats.
 */
class HfClient(
    private val baseUrl: String = DEFAULT_BASE_URL,
    private val token: String? = null,
    private val http: OkHttpClient = defaultHttpClient(),
) : AutoCloseable {

    // ---- Explore --------------------------------------------------------------------------

    suspend fun search(query: String, limit: Int = 20): List<HfSearchItem> {
        val url = baseUrl.toHttpUrl().newBuilder()
            .addPathSegment("api")
            .addPathSegment("models")
            .addQueryParameter("search", query)
            .addQueryParameter("filter", "gguf")
            .addQueryParameter("sort", "downloads")
            .addQueryParameter("direction", "-1")
            .addQueryParameter("limit", limit.coerceIn(1, 100).toString())
            // `full=true` adds `cardData` (description, license); same endpoint, same JSON shape.
            .addQueryParameter("full", "true")
            .build()
        return HfParsing.parseSearch(Json.parse(getText(url)))
    }

    suspend fun repoInfo(repoId: String): HfRepoInfo? {
        val url = baseUrl.toHttpUrl().newBuilder()
            .addPathSegment("api")
            .addPathSegment("models")
            .also { builder -> repoSegments(repoId).forEach(builder::addPathSegment) }
            .build()
        val json = try {
            Json.parse(getText(url))
        } catch (e: HfException) {
            if (e.httpCode == 404) return null else throw e
        }
        return HfParsing.parseRepo(json, repoId)
    }

    /** All files in the repo. `recursive=true` is required for quants kept in subfolders. */
    suspend fun tree(repoId: String): List<HfTreeFile> {
        val url = baseUrl.toHttpUrl().newBuilder()
            .addPathSegment("api")
            .addPathSegment("models")
            .also { builder -> repoSegments(repoId).forEach(builder::addPathSegment) }
            .addPathSegment("tree")
            .addPathSegment("main")
            .addQueryParameter("recursive", "true")
            .build()
        return HfParsing.parseTree(Json.parse(getText(url)))
    }

    /** README text for the details panel; empty when the repo has none. */
    suspend fun readme(repoId: String, maxChars: Int = 64 * 1024): String {
        val url = baseUrl.toHttpUrl().newBuilder()
            .also { builder -> repoSegments(repoId).forEach(builder::addPathSegment) }
            .addPathSegment("raw")
            .addPathSegment("main")
            .addPathSegment("README.md")
            .build()
        return try {
            val text = getText(url)
            if (text.length > maxChars) text.take(maxChars) else text
        } catch (e: HfException) {
            if (e.httpCode == 404) "" else throw e
        }
    }

    // ---- Header peek (§8) -----------------------------------------------------------------

    /**
     * Reads just the GGUF header over HTTP and parses it, so the detail panel can show a fit
     * badge **before** downloading.
     *
     * One initial 1 MiB range request; doubles only when the parser says the header needs more,
     * up to [GgufInspector.MAX_HEADER_BYTES]. Returns null on any failure — an unpeekable file
     * is simply left with no badge, never with a guessed one.
     */
    suspend fun peek(repoId: String, path: String, sizeBytes: Long): GgufInfo? {
        if (sizeBytes <= 0L) return null
        var want = minOf(INITIAL_PEEK_BYTES, sizeBytes)
        var bytes = rangeBytes(repoId, path, 0L, want - 1L) ?: return null
        repeat(8) {
            when (val result = GgufParser.parsePrefix(bytes, sizeBytes)) {
                is ParseResult.Ok -> return result.info
                is ParseResult.NeedMore -> {
                    val next = maxOf(want * 2, result.atLeast)
                    if (next <= bytes.size || next > GgufInspector.MAX_HEADER_BYTES) return null
                    if (bytes.size >= sizeBytes) return null
                    want = minOf(next, sizeBytes)
                    // Append only what is missing. Re-fetching from byte 0 would double the
                    // transfer: a 135M model's header is ~1.8 MB, i.e. two range windows.
                    val more = rangeBytes(repoId, path, bytes.size.toLong(), want - 1L) ?: return null
                    if (more.isEmpty()) return null
                    bytes += more
                }
                is ParseResult.Error -> return null
            }
        }
        return null
    }

    private suspend fun rangeBytes(repoId: String, path: String, start: Long, endInclusive: Long): ByteArray? =
        withContext(Dispatchers.IO) {
            val request = request(resolveUrl(repoId, path))
                .header("Range", "bytes=$start-$endInclusive")
                .build()
            http.newCall(request).execute().use { response ->
                if (response.code == 416) return@withContext null
                ensureSuccess(response, "peek $repoId/$path")
                // A server that ignores Range answers 200 and starts at byte 0. That is fine
                // for the first window but would silently corrupt a suffix append.
                if (start > 0L && response.code != 206) return@withContext null
                val body = response.body ?: return@withContext null
                val wanted = (endInclusive - start + 1L).toInt()
                // A server that ignores Range answers 200; the body then starts at byte 0, so
                // reading only `wanted` bytes is still exactly the prefix we asked for.
                val source = body.source()
                val buffer = ByteArray(wanted)
                var read = 0
                while (read < wanted) {
                    val n = source.read(buffer, read, wanted - read)
                    if (n < 0) break
                    read += n
                }
                if (read == 0) null else buffer.copyOf(read)
            }
        }

    // ---- Download (§8) ---------------------------------------------------------------------

    data class DownloadOutcome(
        val file: File,
        val bytes: Long,
        val verified: Boolean,
        /** True when the completed file was already on disk and did not need transferring. */
        val skipped: Boolean,
    )

    class HashMismatchException(expected: String, actual: String) : IOException(
        "SHA-256 mismatch: expected $expected, got $actual (partial file deleted)",
    )

    /**
     * Resumable download of one GGUF file into [destDir].
     *
     * * The transfer target is `<name>.gguf.part`; Range resumes from its current length.
     * * If the server ignores Range (200) the partial file restarts; if it answers 416 the
     *   partial is already complete and only verification runs.
     * * SHA-256 is checked against the LFS oid **before** an atomic rename, and a mismatch
     *   deletes the partial so a retry starts cleanly.
     * * An interrupted transfer leaves the partial file on disk; the next call resumes it.
     *
     * @param onProgress (bytesWritten, totalBytes) for this file, called per chunk.
     */
    suspend fun downloadFile(
        repoId: String,
        path: String,
        expectedSize: Long,
        sha256: String?,
        destDir: File,
        onProgress: (Long, Long) -> Unit = { _, _ -> },
    ): DownloadOutcome {
        val job = currentCoroutineContext()[Job]
        if (!destDir.isDirectory && !destDir.mkdirs()) {
            throw IOException("cannot create models dir: $destDir")
        }
        val name = path.substringAfterLast('/')
        val target = File(destDir, name)
        val part = File(destDir, "$name.part")

        // Already finished and intact: never re-download a verified file.
        if (target.isFile && expectedSize > 0L && target.length() == expectedSize) {
            if (sha256 == null) {
                return DownloadOutcome(target, target.length(), verified = false, skipped = true)
            }
            if (sha256File(target).equals(sha256, ignoreCase = true)) {
                return DownloadOutcome(target, target.length(), verified = true, skipped = true)
            }
            target.delete()
        }

        if (part.isFile && expectedSize > 0L && part.length() > expectedSize) part.delete()
        if (part.isFile && expectedSize > 0L && part.length() == expectedSize) {
            verifyAndFinish(part, target, expectedSize, sha256)
            return DownloadOutcome(target, target.length(), verified = sha256 != null, skipped = false)
        }

        val existing = if (part.isFile) part.length() else 0L
        val request = request(resolveUrl(repoId, path)).apply {
            if (existing > 0L) header("Range", "bytes=$existing-")
        }.build()

        withContext(Dispatchers.IO) {
            http.newCall(request).execute().use { response ->
                if (response.code == 416) {
                    // Our partial already covers the whole resource; verification follows below.
                    onProgress(part.length(), part.length())
                    return@use true
                }
                ensureSuccess(response, "download $repoId/$path")

                val resuming = existing > 0L && response.code == 206
                if (resuming) {
                    val start = response.header("Content-Range")
                        ?.removePrefix("bytes ")
                        ?.substringBefore('-')
                        ?.trim()
                        ?.toLongOrNull()
                    if (start != null && start != existing) {
                        part.delete()
                        throw IOException(
                            "server resumed at byte $start, expected $existing for $repoId/$path",
                        )
                    }
                }
                val append = resuming
                val serverTotal = totalBytesFrom(response, if (append) existing else 0L)
                val total = if (serverTotal > 0L) serverTotal else expectedSize

                val body = response.body ?: throw HfException("empty response body for $repoId/$path")
                var written = if (append) existing else 0L
                onProgress(written, total)

                FileOutputStream(part, append).use { out ->
                    val input = body.byteStream()
                    val buffer = ByteArray(COPY_BUFFER)
                    while (true) {
                        job?.ensureActive()
                        val read = input.read(buffer)
                        if (read < 0) break
                        out.write(buffer, 0, read)
                        written += read
                        onProgress(written, total)
                    }
                    out.flush()
                    // Make the completed shard durable before the rename; the partial file must
                    // also survive a process kill mid-transfer, which per-chunk writes already do.
                    runCatching { out.fd.sync() }
                }

                if (total > 0L && written < total) {
                    throw IOException("truncated download: $written of $total bytes for $repoId/$path")
                }
                false
            }
        }

        // Runs for a normal transfer and for the 416 case; it is also the size check.
        verifyAndFinish(part, target, expectedSize, sha256)
        return DownloadOutcome(target, target.length(), verified = sha256 != null, skipped = false)
    }

    /**
     * Verifies the partial, then renames atomically. A size mismatch counts as corruption even
     * when no hash was published, because a truncated GGUF fails later with a worse error.
     */
    private fun verifyAndFinish(part: File, target: File, expectedSize: Long, sha256: String?) {
        if (!part.isFile) throw IOException("partial file disappeared: ${part.name}")
        val length = part.length()
        if (expectedSize > 0L && length != expectedSize) {
            part.delete()
            throw IOException(
                "size mismatch for ${part.name}: expected $expectedSize, got $length (partial deleted)",
            )
        }
        if (sha256 != null) {
            val actual = sha256File(part)
            if (!actual.equals(sha256, ignoreCase = true)) {
                part.delete()
                throw HashMismatchException(sha256, actual)
            }
        }
        // Files.move with ATOMIC_MOVE is API 26+; minSdk is 28. Same directory, so the rename
        // cannot cross a filesystem boundary.
        try {
            Files.move(
                part.toPath(),
                target.toPath(),
                StandardCopyOption.ATOMIC_MOVE,
                StandardCopyOption.REPLACE_EXISTING,
            )
        } catch (_: Exception) {
            if (!part.renameTo(target)) {
                throw IOException("cannot rename ${part.name} to ${target.name}")
            }
        }
    }

    fun sha256File(file: File): String {
        val digest = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { input ->
            val buffer = ByteArray(1 shl 20)
            while (true) {
                val read = input.read(buffer)
                if (read < 0) break
                digest.update(buffer, 0, read)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it) }
    }

    // ---- plumbing --------------------------------------------------------------------------

    class HfException(
        message: String,
        val httpCode: Int? = null,
        val gated: Boolean = false,
        cause: Throwable? = null,
    ) : IOException(message, cause)

    private fun resolveUrl(repoId: String, path: String): HttpUrl {
        val builder = baseUrl.toHttpUrl().newBuilder()
        repoSegments(repoId).forEach(builder::addPathSegment)
        builder.addPathSegment("resolve").addPathSegment("main")
        path.split('/').forEach { if (it.isNotEmpty()) builder.addPathSegment(it) }
        return builder.build()
    }

    private fun request(url: HttpUrl): Request.Builder =
        Request.Builder()
            .url(url)
            .header("User-Agent", USER_AGENT)
            .apply { token?.takeIf { it.isNotBlank() }?.let { header("Authorization", "Bearer $it") } }

    private suspend fun getText(url: HttpUrl): String = withContext(Dispatchers.IO) {
        val request = request(url).header("Accept", "application/json, text/plain, */*").build()
        http.newCall(request).execute().use { response ->
            ensureSuccess(response, url.toString())
            response.body?.string().orEmpty()
        }
    }

    private fun ensureSuccess(response: Response, what: String) {
        if (response.isSuccessful) return
        if (response.code == 401 || response.code == 403) {
            throw HfException(
                "This repository is gated: add a Hugging Face token in Settings ($what)",
                httpCode = response.code,
                gated = true,
            )
        }
        if (response.code == 404) {
            throw HfException("Not found: $what", httpCode = 404)
        }
        throw HfException("HTTP ${response.code} for $what", httpCode = response.code)
    }

    /** `Content-Range: bytes 100-199/12345` → 12345; falls back to Content-Length. */
    private fun totalBytesFrom(response: Response, alreadyHave: Long): Long {
        val contentRange = response.header("Content-Range")
        if (contentRange != null) {
            val total = contentRange.substringAfterLast('/', "").toLongOrNull()
            if (total != null && total > 0L) return total
        }
        val length = response.body?.contentLength() ?: -1L
        if (length < 0L) return 0L
        return alreadyHave + length
    }

    private fun repoSegments(repoId: String): List<String> =
        repoId.split('/').filter { it.isNotEmpty() }

    override fun close() {
        http.dispatcher.executorService.shutdown()
        http.connectionPool.evictAll()
    }

    companion object {
        const val DEFAULT_BASE_URL = "https://huggingface.co"
        private const val USER_AGENT = "KOMPACTLM/0.1 (Android; offline-llm-engine)"
        private const val INITIAL_PEEK_BYTES = 1L shl 20
        private const val COPY_BUFFER = 256 * 1024

        fun defaultHttpClient(): OkHttpClient = OkHttpClient.Builder()
            .connectTimeout(15, TimeUnit.SECONDS)
            .readTimeout(30, TimeUnit.SECONDS)
            .writeTimeout(30, TimeUnit.SECONDS)
            .retryOnConnectionFailure(true)
            .build()
    }
}
