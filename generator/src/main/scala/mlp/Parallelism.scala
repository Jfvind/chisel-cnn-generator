package mlp

import mac.MacPair
import model.NetworkModel
import shell.AccelConfig

/*
How many multipliers the MLP core builds and how it uses them. MlpCore has one lane per neuron of the widest
layer, and every clock each lane multiplies inputsPerClock inputs by their weights, so a layer with n inputs
takes ceil(n / inputsPerClock) clocks. A multiplier takes one of two forms: "packed" lets two neighbouring lanes
share one multiplier per input (MacPair, possible when 3 x bits fits the 25-bit DSP48E1 input, so up to 8 bits),
"single" gives every lane its own (Mac). The core therefore builds

    ceil(lanes / 2) x inputsPerClock   multipliers when packed
    lanes x inputsPerClock             multipliers when single

Whether Vivado puts a multiplier in a DSP48E1 or in LUTs is its own choice (at 4 bits it uses no DSPs at all), so
the generator does not try to predict it: both settings are knobs to sweep, and the Vivado build is the measurement.

inputsPerClock has to divide the pixels per stream word, so a group of inputs never spans two words. Each of the
two settings is either fixed by the user (AccelConfig.inputsPerClock > 0, AccelConfig.multiplier "packed" or
"single") or chosen here: packed whenever the widths allow it, and the largest inputsPerClock of at most 4 (packed)
or 2 (single) that divides the pixels per word, which sizes the MNIST core to the PYNQ-Z2's 220 DSPs.

    multiplier = auto,   inputsPerClock = auto   MNIST 784-128-10, 8 bit: packed, 4 per clock, 256 multipliers
    multiplier = single, inputsPerClock = 8      MNIST 784-128-10, 4 bit: single, 8 per clock, 1024 multipliers
*/

object Parallelism {
    case class Choice(inputsPerClock: Int, packed: Boolean) {
        def multiplier: String = if (packed) "packed" else "single"
    }

    val Multipliers = Set("auto", "packed", "single")

    def choose(config: AccelConfig, network: NetworkModel): Choice = {
        val bits          = network.quantization.activationBits
        val pixelsPerBeat = config.pixelsPerBeat
        val divisors      = (1 to pixelsPerBeat).filter(pixelsPerBeat % _ == 0)

        val packed = config.multiplier match {
            case "auto"   => MacPair.fits(bits)
            case "packed" =>
                require(MacPair.fits(bits), s"multiplier packed needs at most 8-bit weights (3 x bits <= 25), got $bits bits")
                true
            case "single" => false
        }
        val inputs =
            if (config.inputsPerClock > 0) {
                require(divisors.contains(config.inputsPerClock),
                    s"inputsPerClock ${config.inputsPerClock} must divide the $pixelsPerBeat pixels per stream word " +
                    s"(${config.streamW}-bit words, $bits-bit pixels): one of ${divisors.mkString(", ")}")
                config.inputsPerClock
            } else divisors.filter(_ <= (if (packed) 4 else 2)).max
        Choice(inputs, packed)
    }
}
