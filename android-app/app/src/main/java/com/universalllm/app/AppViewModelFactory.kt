package com.universalllm.app

import com.universalllm.app.engine.contract.Engine

import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewmodel.CreationExtras
import kotlin.reflect.KClass
import com.universalllm.app.viewmodel.ChatViewModel
import com.universalllm.app.viewmodel.DefaultsViewModel
import com.universalllm.app.viewmodel.ExploreViewModel
import com.universalllm.app.viewmodel.LibraryViewModel
import com.universalllm.app.viewmodel.LoadedViewModel
import com.universalllm.app.viewmodel.TaskManagerViewModel

/**
 * One factory for all six screen ViewModels. Every ViewModel takes the
 * [Engine] (and the [AppSession] where a screen needs shared session state).
 * At integration nothing here changes — only the Engine passed in does.
 */
class AppViewModelFactory(
  private val engine: Engine,
  private val session: AppSession
) : ViewModelProvider.Factory {

  @Suppress("UNCHECKED_CAST")
  override fun <T : ViewModel> create(modelClass: KClass<T>, extras: CreationExtras): T {
    return when (modelClass) {
      ChatViewModel::class -> ChatViewModel(engine, session)
      ExploreViewModel::class -> ExploreViewModel(engine, session)
      LibraryViewModel::class -> LibraryViewModel(engine, session)
      LoadedViewModel::class -> LoadedViewModel(engine, session)
      DefaultsViewModel::class -> DefaultsViewModel(engine, session)
      TaskManagerViewModel::class -> TaskManagerViewModel(engine)
      else -> throw IllegalArgumentException("Unknown ViewModel: ${modelClass.simpleName}")
    } as T
  }
}
