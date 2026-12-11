package com.universalllm.app.engine.download

import com.universalllm.app.engine.contract.DownloadProgress
import com.universalllm.app.engine.contract.DownloadState
import com.universalllm.app.engine.hf.HfClient
import com.universalllm.app.engine.hf.HfParsing
import com.universalllm.app.engine.store.LocalModelStore
import java.io.File
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.channelFlow

/**
 * §8 download flow: shard sets are transferred sequentially, each into `<name>.gguf.part`,
 * SHA-256 verified against `lfs.oid`, then renamed atomically by [HfClient.downloadFile].
 *
 * Progress is emitted at most every 250 ms (plus the first chunk and completion), because a
 * 1-hour transfer at 256 KiB chunks would otherwise push thousands of UI events.
 * Failures are emitted as a final [DownloadState.Failed] with a message; the partial file is
 * deliberately kept so the next call resumes instead of starting over.
 */
class ModelDownloader(
    private val client: HfClient,
    private val store: LocalModelStore,
) {

    fun download(repoId: String, path: String): Flow<DownloadProgress> = channelFlow {
        val started = System.nanoTime()
        var lastEmit = started
        var lastOverall = 0L
        var windowBytes = 0L
        var windowStart = started
        var doneBytes = 0L
        var totalBytes = 0L
        var filesTotal = 0
        var filesCompleted = 0
        var currentFile = path

        fun progress(state: DownloadState, speed: Double, error: String? = null): DownloadProgress {
            // On failure/cancel, `doneBytes` alone would report the last *finished* shard and
            // hide the megabytes already written to the `.part` file. Count them so the UI can
            // honestly say "paused at 26 %" and show the resume point.
            val partial = if (state == DownloadState.Done) 0L else {
                val part = File(store.dir, currentFile.substringAfterLast('/') + ".part")
                if (part.isFile) part.length() else 0L
            }
            val reached = if (state == DownloadState.Done) totalBytes else doneBytes + partial
            val capped = if (totalBytes > 0L) reached.coerceAtMost(totalBytes) else reached
            return DownloadProgress(
                repoId = repoId,
                file = currentFile,
                bytesDownloaded = capped,
                totalBytes = totalBytes,
                bytesPerSecond = speed,
                filesDone = filesCompleted,
                filesTotal = filesTotal,
                state = state,
                sha256 = null,
                error = error,
            )
        }

        trySend(
            DownloadProgress(
                repoId = repoId,
                file = currentFile,
                bytesDownloaded = 0L,
                totalBytes = 0L,
                bytesPerSecond = 0.0,
                filesDone = 0,
                filesTotal = 0,
                state = DownloadState.Queued,
            ),
        )

        try {
            val tree = client.tree(repoId)
            val files = HfParsing.shardSet(tree, path)
            if (files.isEmpty()) {
                trySend(
                    DownloadProgress(
                        repoId, path, 0L, 0L, 0.0, 0, 0,
                        DownloadState.Failed,
                        error = "file not found in $repoId: $path",
                    ),
                )
                return@channelFlow
            }

            filesTotal = files.size
            totalBytes = files.sumOf { it.sizeBytes }

            files.forEachIndexed { index, shard ->
                currentFile = shard.path
                trySend(
                    DownloadProgress(
                        repoId = repoId,
                        file = shard.path,
                        bytesDownloaded = doneBytes,
                        totalBytes = totalBytes,
                        bytesPerSecond = 0.0,
                        filesDone = index,
                        filesTotal = filesTotal,
                        state = DownloadState.Downloading,
                        sha256 = shard.sha256,
                    ),
                )

                val before = doneBytes
                client.downloadFile(
                    repoId = repoId,
                    path = shard.path,
                    expectedSize = shard.sizeBytes,
                    sha256 = shard.sha256,
                    destDir = store.dir,
                ) { written, _ ->
                    val overall = before + written
                    val now = System.nanoTime()
                    windowBytes += (overall - lastOverall).coerceAtLeast(0L)
                    lastOverall = overall

                    val elapsed = (now - lastEmit) / 1e9
                    if (elapsed >= EMIT_SECONDS || (index == files.lastIndex && written >= shard.sizeBytes)) {
                        val window = (now - windowStart) / 1e9
                        val speed = if (window > 0.0) windowBytes / window else 0.0
                        trySend(
                            DownloadProgress(
                                repoId = repoId,
                                file = shard.path,
                                bytesDownloaded = overall,
                                totalBytes = totalBytes,
                                bytesPerSecond = speed,
                                filesDone = index,
                                filesTotal = filesTotal,
                                state = DownloadState.Downloading,
                                sha256 = shard.sha256,
                            ),
                        )
                        lastEmit = now
                        windowStart = now
                        windowBytes = 0L
                    }
                }

                doneBytes = (before + shard.sizeBytes).coerceAtMost(totalBytes)
                filesCompleted = index + 1
                lastOverall = doneBytes
            }

            trySend(
                DownloadProgress(
                    repoId = repoId,
                    file = files.last().path,
                    bytesDownloaded = totalBytes,
                    totalBytes = totalBytes,
                    bytesPerSecond = averageSpeed(started, totalBytes),
                    filesDone = filesTotal,
                    filesTotal = filesTotal,
                    state = DownloadState.Done,
                    sha256 = files.lastOrNull { it.sha256 != null }?.sha256,
                ),
            )
        } catch (cancelled: CancellationException) {
            trySend(progress(DownloadState.Cancelled, 0.0))
            throw cancelled
        } catch (t: Throwable) {
            trySend(
                progress(
                    DownloadState.Failed,
                    averageSpeed(started, doneBytes),
                    error = t.message ?: t.javaClass.simpleName,
                ),
            )
        }
    }

    private fun averageSpeed(startedNanos: Long, bytes: Long): Double {
        val seconds = (System.nanoTime() - startedNanos) / 1e9
        return if (seconds > 0.0 && bytes > 0L) bytes / seconds else 0.0
    }

    private companion object {
        const val EMIT_SECONDS = 0.25
    }
}

