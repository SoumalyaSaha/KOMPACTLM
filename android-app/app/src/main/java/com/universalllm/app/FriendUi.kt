package com.universalllm.app

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.consumeWindowInsets
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.ArrowBack
import androidx.compose.material.icons.automirrored.filled.Chat
import androidx.compose.material.icons.filled.Dashboard
import androidx.compose.material.icons.filled.Explore
import androidx.compose.material.icons.automirrored.filled.LibraryBooks
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationRail
import androidx.compose.material3.NavigationRailItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.unit.dp
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.launch
import com.universalllm.app.theme.UniversalLlmTheme
import com.universalllm.app.ui.ChatScreen
import com.universalllm.app.ui.DefaultsScreen
import com.universalllm.app.ui.ExploreScreen
import com.universalllm.app.ui.LibraryScreen
import com.universalllm.app.ui.LoadedInstancesScreen
import com.universalllm.app.ui.TaskManagerScreen

/**
 * Source-only integration seam. The existing host Activity owns the authoritative
 * Engine, manifest/service, and permission prompts. Keep owner across rotation.
 */
class FriendUiOwner(
  engine: com.universalllm.app.engine.contract.Engine,
  loadedPath: kotlinx.coroutines.flow.Flow<String?>? = null,
) : androidx.lifecycle.ViewModel() {
  private val engine = engine
  val session = AppSession()
  val factory = AppViewModelFactory(engine, session)
  init {
    if (loadedPath != null) viewModelScope.launch {
      loadedPath.collect { path ->
        val known = session.loaded.value
        if ((known != null && path != known.model.path) || (path == null && session.uncertainPath.value != null)) session.clearLoaded()
      }
    }
  }
  override fun onCleared() {
    (engine as? AutoCloseable)?.close() // This is not eject.
  }
}

@Composable
fun FriendUi(owner: FriendUiOwner, demo: Boolean = false) {
  UniversalLlmTheme { AppShell(factory = owner.factory, demo = demo) }
}

enum class Tab(val label: String, val icon: ImageVector) {
  CHAT("Chat", Icons.AutoMirrored.Filled.Chat),
  EXPLORE("Explore", Icons.Filled.Explore),
  LIBRARY("Library", Icons.AutoMirrored.Filled.LibraryBooks),
  LOADED("Loaded", Icons.Filled.Memory),
  TASK_MANAGER("Task Mgr", Icons.Filled.Dashboard)
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun AppShell(factory: AppViewModelFactory, demo: Boolean) {
  var tab by rememberSaveable { mutableStateOf(Tab.CHAT) }
  var showDefaults by rememberSaveable { mutableStateOf(false) }

  BackHandler(enabled = showDefaults) { showDefaults = false }

  val navigate: (Tab) -> Unit = { tab = it; showDefaults = false }

  BoxWithConstraints(Modifier.fillMaxSize()) {
    // Tablets / landscape get a left NavigationRail like LM Studio (UI_BRIEF §1).
    val wide = maxWidth >= 840.dp
    if (wide) {
      Row(Modifier.fillMaxSize()) {
        NavigationRail {
          Tab.entries.forEach { t ->
            NavigationRailItem(
              selected = !showDefaults && tab == t,
              onClick = { tab = t; showDefaults = false },
              icon = { Icon(t.icon, contentDescription = t.label) },
              label = { Text(t.label) }
            )
          }
          Spacer(Modifier.weight(1f))
          NavigationRailItem(
            selected = showDefaults,
            onClick = { showDefaults = true },
            icon = { Icon(Icons.Filled.Settings, contentDescription = "Settings") },
            label = { Text("Settings") }
          )
        }
        Column(Modifier.weight(1f)) {
          AppTopBar(
            showDefaults = showDefaults,
            tab = tab,
            chatOwnsTopBar = !showDefaults && tab == Tab.CHAT,
            demo = demo,
            onBack = { showDefaults = false },
            onSettings = { showDefaults = true }
          )
          AppContent(tab = tab, showDefaults = showDefaults, factory = factory, onNavigate = navigate, demo = demo, onSettings = { showDefaults = true })
        }
      }
    } else {
      Scaffold(
        topBar = {
          AppTopBar(
            showDefaults = showDefaults,
            tab = tab,
            chatOwnsTopBar = !showDefaults && tab == Tab.CHAT,
            demo = demo,
            onBack = { showDefaults = false },
            onSettings = { showDefaults = true }
          )
        },
        bottomBar = {
          NavigationBar(containerColor = androidx.compose.material3.MaterialTheme.colorScheme.surface) {
            Tab.entries.forEach { t ->
              NavigationBarItem(
                selected = !showDefaults && tab == t,
                onClick = { tab = t; showDefaults = false },
                icon = { Icon(t.icon, contentDescription = t.label) },
                label = { Text(t.label) }
              )
            }
          }
        }
      ) { padding ->
        Box(Modifier.padding(padding).consumeWindowInsets(padding)) {
          AppContent(tab = tab, showDefaults = showDefaults, factory = factory, onNavigate = navigate, demo = demo, onSettings = { showDefaults = true })
        }
      }
    }
  }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun AppTopBar(showDefaults: Boolean, tab: Tab, chatOwnsTopBar: Boolean, demo: Boolean, onBack: () -> Unit, onSettings: () -> Unit) {
  if (chatOwnsTopBar) return
  TopAppBar(
    title = { Text(if (showDefaults) "Settings" else when (tab) {
      Tab.CHAT -> "Universal LLM"
      Tab.EXPLORE -> "Explore"
      Tab.LIBRARY -> "Library"
      Tab.LOADED -> "Loaded Instances"
      Tab.TASK_MANAGER -> "Task Manager"
    }) },
    navigationIcon = {
      if (showDefaults) {
        IconButton(onClick = onBack) {
          Icon(Icons.AutoMirrored.Filled.ArrowBack, contentDescription = "Back")
        }
      }
    },
    actions = {
      // Explicitly opt in to demo labeling when using a test engine.
      if (demo) Text("MOCK", style = androidx.compose.material3.MaterialTheme.typography.labelSmall)
      if (!showDefaults) {
        IconButton(onClick = onSettings) {
          Icon(Icons.Filled.Settings, contentDescription = "Settings")
        }
      }
    }
  )
}

@Composable
fun AppContent(
  tab: Tab,
  showDefaults: Boolean,
  factory: AppViewModelFactory,
  onNavigate: (Tab) -> Unit,
  demo: Boolean,
  onSettings: () -> Unit
) {
  if (showDefaults) {
    DefaultsScreen(factory = factory)
    return
  }
  when (tab) {
    Tab.CHAT -> ChatScreen(
      factory = factory,
      onNavigateToLibrary = { onNavigate(Tab.LIBRARY) },
      demo = demo, onSettings = onSettings, onNavigate = onNavigate
    )
    Tab.EXPLORE -> ExploreScreen(factory = factory)
    Tab.LIBRARY -> LibraryScreen(
      factory = factory,
      onNavigateToLoaded = { onNavigate(Tab.LOADED) },
      onNavigateToExplore = { onNavigate(Tab.EXPLORE) }
    )
    Tab.LOADED -> LoadedInstancesScreen(
      factory = factory,
      onNavigateToLibrary = { onNavigate(Tab.LIBRARY) }
    )
    Tab.TASK_MANAGER -> TaskManagerScreen(factory = factory)
  }
}
