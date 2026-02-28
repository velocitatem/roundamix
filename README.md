![](./roundabout.gif)

> If you ever drove in Spain, you might notice their affinity for roundabouts. If you enter a system of 3 roundabouts in a village and take not of both the cars infront and behind you, by the last roundabout its highly probably you wont be between the same two neighbors.

### Benchmark Snapshot

Our optimized roundabout shuffler is now close to standard random shuffling quality.

- **Kendall-tau:** `0.4907` (optimized) vs `0.5030` (Fisher-Yates) -> **97.5%** of Fisher-Yates mixing.
- **Chi-squared uniformity p-value:** `0.5858` (optimized) vs `0.5546` (Fisher-Yates) -> both pass.
- **Bit bias:** `+0.0051` (optimized) vs `+0.0085` (Fisher-Yates) -> both near zero.
- **Total variation distance:** `0.0835` (optimized) vs `0.0824` (Fisher-Yates).

In short: this is not just a neat metaphor - it performs nearly on par with a classic shuffle while keeping the roundabout-style process.
