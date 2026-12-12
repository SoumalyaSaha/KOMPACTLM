package com.universalllm.app.viewmodel

import org.junit.Assert.assertEquals
import org.junit.Test

/**
 * The Library slider used 127 coarse steps over 512..32768, so a drag landed on values such as
 * 1772 and appeared to snap back. Custom context is now rounded to a stable 64-token grid.
 */
class ContextWindowSelectionTest {

  @Test
  fun roundsToTheNearest64TokensInsteadOfA252TokenTick() {
    assertEquals(1792, roundContextTokens(1772))
    assertEquals(2048, roundContextTokens(2048))
    assertEquals(4032, roundContextTokens(4000))
    assertEquals(8192, roundContextTokens(8192))
  }

  @Test
  fun clampsToTheSupportedRange() {
    assertEquals(512, roundContextTokens(1))
    assertEquals(512, roundContextTokens(511))
    assertEquals(32_768, roundContextTokens(99_999))
  }

  @Test
  fun keepsEveryPowerOfTwoExact() {
    for (tokens in listOf(2048, 4096, 8192, 16_384, 32_768)) {
      assertEquals(tokens, roundContextTokens(tokens))
    }
  }
}
