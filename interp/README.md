# Interpretability line

Yihan leads, Emily helps.

**Before the conversions:** on A0, use probing / logit lens to find the layer from which the value "5" becomes readable at the `A=B` position in order ①. Write the resulting predictions into [`predictions/`](../predictions/) with a date and commit them before the conversions run.

**After the conversions:**
- Activation patching: swap activations between A0 and A2 to locate which layers do the two hops after conversion.
- Attention analysis: check whether A2 moves the compositional reasoning to the question position.

Main figure: readability of "5" at each layer, layer on the x-axis, a vertical line at the split point.

## Code

_Not written yet._
