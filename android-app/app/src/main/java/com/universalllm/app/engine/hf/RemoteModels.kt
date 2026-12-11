package com.universalllm.app.engine.hf

import com.universalllm.app.engine.contract.GgufFile
import com.universalllm.app.engine.contract.ModelDetail
import com.universalllm.app.engine.contract.ModelSummary
import com.universalllm.app.engine.gguf.GgufInfo
import com.universalllm.app.engine.gguf.GgufTensor
import com.universalllm.app.engine.planner.Guardrail
import com.universalllm.app.engine.planner.KvType
import com.universalllm.app.engine.planner.Planner
import com.universalllm.app.engine.profiler.DeviceProfileLike
import com.universalllm.app.engine.util.Quant
import java.util.concurrent.atomic.AtomicInteger
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit

/**
 * The Explore tab's engine-side model (§8): search, detail, and per-file fit badges computed
 * **before** downloading.
 *
 * Badges need three things the search API does not return: the GGUF header, this device, and the
 * planner. [HfClient.peek] fetches only the header over Range; [Planner] turns it into a plan;
 * [peekCache] keeps the result keyed by content hash.
 *
 * Peeking costs a request per *file*, so the detail call is bounded rather than exhaustive:
 * `maxPeekGroups` model options (recommended quant first, then smallest) and `maxPeekRequests`
 * HTTP calls in total. Anything not inspected keeps `badge = null` instead of a guessed verdict.
 * A split set is peeked shard by shard because each shard's header lists only its own tensors —
 * planning from shard 1 alone would under-count weights and promise a fit that does not exist.
 */
class RemoteModels(
    private val client: HfClient,
    private val device: () -> DeviceProfileLike,
    private val guardrail: () -> Guardrail = { Guardrail.balanced },
    private val kvType: KvType = KvType.Q8_0,
    private val peekCache: PeekCache = MemoryPeekCache(),
    private val maxPeekGroups: Int = 6,
    private val maxPeekRequests: Int = 16,
) {

    suspend fun search(
        query: String,
        limit: Int = 20,
        nowEpochMs: Long = System.currentTimeMillis(),
    ): List<ModelSummary> =
        client.search(query, limit).map { HfParsing.toSummary(it, nowEpochMs) }

    suspend fun detail(
        repoId: String,
        nowEpochMs: Long = System.currentTimeMillis(),
    ): ModelDetail {
        val info = client.repoInfo(repoId)
            ?: throw HfClient.HfException("Not found: $repoId", httpCode = 404)
        val tree = client.tree(repoId)
        val ggufs = tree.filter { it.path.endsWith(".gguf", ignoreCase = true) }
        if (ggufs.isEmpty()) {
            throw HfClient.HfException("No GGUF files in $repoId")
        }

        val groups = HfParsing.shardGroups(ggufs)
        val recommendedQuant = HfParsing.recommendedQuant(ggufs.map { Quant.fromFileName(it.path) })
        val recommendedGroup = groups.firstOrNull {
            recommendedQuant != null && Quant.fromFileName(it.firstPath).equals(recommendedQuant, true)
        }

        val ordered = groups.sortedWith(
            compareBy<HfParsing.ShardGroup> { if (it.firstPath == recommendedGroup?.firstPath) 0 else 1 }
                .thenBy { it.totalBytes },
        )

        val deviceNow = device()
        val guard = guardrail()
        // Peeking is network-bound (up to ~2 MB per header), so the budgeted groups run
        // concurrently, three at a time. Results keep the deterministic order of [ordered].
        val budget = AtomicInteger(maxPeekRequests)
        val permits = Semaphore(3)
        val planned = coroutineScope {
            ordered.take(maxPeekGroups).map { group ->
                async(Dispatchers.IO) {
                    permits.withPermit {
                        val merged = loadGroup(repoId, group, budget) ?: return@withPermit null
                        Triple(
                            group.firstPath,
                            merged,
                            Planner.plan(
                                info = merged,
                                device = deviceNow,
                                guardrail = guard,
                                kvType = kvType,
                                downloading = true,
                            ),
                        )
                    }
                }
            }.awaitAll().filterNotNull()
        }
        val planByPath = planned.associate { (path, _, plan) -> path to plan }
        val archPeeked = planned.firstOrNull()?.second?.arch

        val files = groups.map { group ->
            val plan = planByPath[group.firstPath]
            val weights = plan?.weightsBytes ?: 0L
            val hot = plan?.hotBytes ?: 0L
            GgufFile(
                name = group.firstPath,
                quant = Quant.fromFileName(group.firstPath),
                sizeBytes = group.totalBytes,
                badge = plan?.badge,
                recommended = recommendedGroup != null && group.firstPath == recommendedGroup.firstPath,
                ramPinnedBytes = hot,
                flashStreamedBytes = (weights - hot).coerceAtLeast(0L),
                sha256 = group.files.firstOrNull()?.sha256,
                shardCount = group.shardCount,
            )
        }.sortedBy { it.sizeBytes }

        return ModelDetail(
            summary = HfParsing.toSummary(
                HfSearchItem(
                    repoId = repoId,
                    downloads = info.downloads,
                    likes = info.likes,
                    updatedIso = info.updatedIso,
                    description = info.description,
                    tags = info.tags,
                    pipelineTag = info.pipelineTag,
                ),
                nowEpochMs,
            ),
            files = files,
            parameters = HfParsing.parametersLabel(repoId, info, ggufs.map { it.path }),
            architecture = HfParsing.architecture(archPeeked, info, repoId),
            formats = HfParsing.formats(tree),
            capabilities = HfParsing.capabilities(info, repoId),
            readme = client.readme(repoId),
        )
    }

    private suspend fun loadGroup(
        repoId: String,
        group: HfParsing.ShardGroup,
        budget: AtomicInteger,
    ): GgufInfo? {
        val parts = ArrayList<GgufInfo>(group.files.size)
        val orderedShards = group.files.sortedBy { Quant.shardInfo(it.path)?.second ?: 1 }
        for (shard in orderedShards) {
            val key = peekKey(repoId, shard.path, shard.sha256, shard.sizeBytes)
            val cached = peekCache.get(key)
            if (cached != null) {
                parts += cached
                continue
            }
            val remaining = budget.getAndUpdate { if (it > 0) it - 1 else 0 }
            if (remaining <= 0) return null
            val peeked = client.peek(repoId, shard.path, shard.sizeBytes)
                ?: return null
            peekCache.put(key, peeked)
            parts += peeked
        }
        if (parts.isEmpty()) return null
        return merge(parts, group)
    }

    private fun merge(parts: List<GgufInfo>, group: HfParsing.ShardGroup): GgufInfo {
        val first = parts.first()
        if (parts.size == 1) return first.copy(totalModelBytes = group.totalBytes)

        val tensors = ArrayList<GgufTensor>()
        parts.forEach { tensors += it.tensors }
        return first.copy(
            tensors = tensors,
            fileSize = parts.sumOf { it.fileSize },
            totalModelBytes = group.totalBytes,
            shardIndex = 0,
            shardCount = group.shardCount,
        )
    }

    private data class LoadedGroup(val info: GgufInfo?, val requests: Int)
}
