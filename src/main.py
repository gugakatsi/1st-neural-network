# XOR neural network

import random
import math


NUM_INPUT_NODES = 2
NUM_HIDDEN_NODES = 2
NUM_OUTPUT_NODES = 1

NUM_NODES = (
    NUM_INPUT_NODES
    + NUM_HIDDEN_NODES
    + NUM_OUTPUT_NODES
)

# +1 because we're intentionally using 1-based indexing.
ARRAY_SIZE = NUM_NODES + 1

MAX_ITERATIONS = 50000
LEARNING_RATE = 0.2
TARGET_ERROR = 0.005


def main():
    random.seed(0)

    # IMPORTANT:
    # Don't use [[0.0] * ARRAY_SIZE] * ARRAY_SIZE.
    # That would make every row reference the same list.
    weights = [
        [0.0] * ARRAY_SIZE
        for _ in range(ARRAY_SIZE)
    ]

    values = [0.0] * ARRAY_SIZE
    expectedValues = [0.0] * ARRAY_SIZE
    thresholds = [0.0] * ARRAY_SIZE

    print("Neural network 1st")

    connectNodes(weights, thresholds)

    # Main training loop
    fourInARow = 0

    for counter in range(MAX_ITERATIONS):

        # Generate one training example from XOR.
        trainingExample(
            values,
            expectedValues,
            counter
        )

        # Forward pass.
        activateNetwork(
            weights,
            values,
            thresholds
        )

        # Calculate error and update weights.
        sumOfSquaredErrors = updateWeights(
            weights,
            values,
            expectedValues,
            thresholds
        )

        if sumOfSquaredErrors < TARGET_ERROR:
            fourInARow += 1
        else:
            fourInARow = 0

        if fourInARow >= 4:
            print(
                "Leaving early, Counter:",
                counter
            )
            break

        if counter % 1000 == 0:
            print("Counter:", counter)

    print("End counter:", counter)

    displayNetwork(
        weights,
        values,
        thresholds,
        expectedValues
    )


def connectNodes(weights, thresholds):

    # Set random connection weights.
    #
    # We initialize every possible connection here,
    # even though only input -> hidden and hidden -> output
    # connections are actually used.
    for x in range(1, NUM_NODES + 1):
        for y in range(1, NUM_NODES + 1):
            weights[x][y] = random.randint(0, 200) / 100.0

    # Set random thresholds for hidden and output nodes.
    thresholds[3] = random.uniform(0.0, 2.0)
    thresholds[4] = random.uniform(0.0, 2.0)
    thresholds[5] = random.uniform(0.0, 2.0)


def trainingExample(values, expectedValues, counter):

    if counter % 4 == 0:
        # 1 XOR 1 = 0
        values[1] = 1
        values[2] = 1
        expectedValues[5] = 0

    elif counter % 4 == 1:
        # 0 XOR 1 = 1
        values[1] = 0
        values[2] = 1
        expectedValues[5] = 1

    elif counter % 4 == 2:
        # 1 XOR 0 = 1
        values[1] = 1
        values[2] = 0
        expectedValues[5] = 1

    elif counter % 4 == 3:
        # 0 XOR 0 = 0
        values[1] = 0
        values[2] = 0
        expectedValues[5] = 0

    else:
        print("ACK!")
        exit()


def activateNetwork(weights, values, thresholds):

    # -------------------------------------------------
    # Hidden layer
    # -------------------------------------------------

    for hiddenNode in range(
        1 + NUM_INPUT_NODES,
        1 + NUM_INPUT_NODES + NUM_HIDDEN_NODES
    ):

        weightedInput = 0.0

        # Add weighted inputs.
        for inputNode in range(
            1,
            NUM_INPUT_NODES + 1
        ):
            weightedInput += (
                weights[inputNode][hiddenNode]
                * values[inputNode]
            )

        # Subtract threshold.
        weightedInput -= thresholds[hiddenNode]

        # Sigmoid activation function:
        #
        #     1
        #  ---------
        #  1 + e^-x
        #
        values[hiddenNode] = (
            1.0
            / (1.0 + math.exp(-weightedInput))
        )

    # -------------------------------------------------
    # Output layer
    # -------------------------------------------------

    for outputNode in range(
        1 + NUM_INPUT_NODES + NUM_HIDDEN_NODES,
        NUM_NODES + 1
    ):

        weightedInput = 0.0

        # IMPORTANT:
        # This loops over hiddenNode, not inputNode.
        for hiddenNode in range(
            1 + NUM_INPUT_NODES,
            1 + NUM_INPUT_NODES + NUM_HIDDEN_NODES
        ):
            weightedInput += (
                weights[hiddenNode][outputNode]
                * values[hiddenNode]
            )

        # Subtract threshold.
        weightedInput -= thresholds[outputNode]

        # Sigmoid activation.
        values[outputNode] = (
            1.0
            / (1.0 + math.exp(-weightedInput))
        )


def updateWeights(
    weights,
    values,
    expectedValues,
    thresholds
):

    sumOfSquaredErrors = 0.0

    # -------------------------------------------------
    # Output layer
    # -------------------------------------------------

    for outputNode in range(
        1 + NUM_INPUT_NODES + NUM_HIDDEN_NODES,
        NUM_NODES + 1
    ):

        # Difference between desired and actual output.
        absoluteError = (
            expectedValues[outputNode]
            - values[outputNode]
        )

        # Sum of squared errors.
        sumOfSquaredErrors += (
            absoluteError ** 2
        )

        # -------------------------------------------------
        # Output gradient
        #
        # sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x))
        #
        # Therefore:
        #
        # output gradient =
        #     output
        #     * (1 - output)
        #     * error
        # -------------------------------------------------

        outputErrorGradient = (
            values[outputNode]
            * (1.0 - values[outputNode])
            * absoluteError
        )

        # -------------------------------------------------
        # Hidden layer
        # -------------------------------------------------

        for hiddenNode in range(
            1 + NUM_INPUT_NODES,
            1 + NUM_INPUT_NODES + NUM_HIDDEN_NODES
        ):

            # IMPORTANT:
            #
            # Calculate the hidden gradient BEFORE
            # modifying the hidden -> output weight.
            hiddenErrorGradient = (
                values[hiddenNode]
                * (1.0 - values[hiddenNode])
                * outputErrorGradient
                * weights[hiddenNode][outputNode]
            )

            # -------------------------------------------------
            # Hidden -> output weight
            # -------------------------------------------------

            delta1 = (
                LEARNING_RATE
                * values[hiddenNode]
                * outputErrorGradient
            )

            weights[hiddenNode][outputNode] += delta1

            # -------------------------------------------------
            # Input -> hidden weights
            # -------------------------------------------------

            for inputNode in range(
                1,
                NUM_INPUT_NODES + 1
            ):

                delta2 = (
                    LEARNING_RATE
                    * values[inputNode]
                    * hiddenErrorGradient
                )

                weights[inputNode][hiddenNode] += delta2

            # -------------------------------------------------
            # Hidden threshold
            #
            # The threshold is updated once per hidden node,
            # NOT once per input connection.
            # -------------------------------------------------

            thresholdDelta = (
                LEARNING_RATE
                * -1
                * hiddenErrorGradient
            )

            thresholds[hiddenNode] += thresholdDelta

        # -------------------------------------------------
        # Output threshold
        # -------------------------------------------------

        delta3 = (
            LEARNING_RATE
            * -1
            * outputErrorGradient
        )

        thresholds[outputNode] += delta3

    return sumOfSquaredErrors


def calculateError(
    values,
    expectedValues
):

    sumOfSquaredErrors = 0.0

    for outputNode in range(
        1 + NUM_INPUT_NODES + NUM_HIDDEN_NODES,
        NUM_NODES + 1
    ):

        absoluteError = (
            expectedValues[outputNode]
            - values[outputNode]
        )

        sumOfSquaredErrors += (
            absoluteError ** 2
        )

    return sumOfSquaredErrors


def displayNetwork(
    weights,
    values,
    thresholds,
    expectedValues
):

    print()
    print("Final network:")
    print(" input1 | input2 | output | error")
    print("----------------------------------")

    # -------------------------------------------------
    # 1 XOR 1 = 0
    # -------------------------------------------------

    values[1] = 1
    values[2] = 1
    expectedValues[5] = 0

    activateNetwork(
        weights,
        values,
        thresholds
    )

    sumOfSquaredErrors = calculateError(
        values,
        expectedValues
    )

    print(
        "%8.4f | %8.4f | %8.4f | err: %8.4f"
        % (
            values[1],
            values[2],
            values[5],
            sumOfSquaredErrors
        )
    )

    # -------------------------------------------------
    # 0 XOR 1 = 1
    # -------------------------------------------------

    values[1] = 0
    values[2] = 1
    expectedValues[5] = 1

    activateNetwork(
        weights,
        values,
        thresholds
    )

    sumOfSquaredErrors = calculateError(
        values,
        expectedValues
    )

    print(
        "%8.4f | %8.4f | %8.4f | err: %8.4f"
        % (
            values[1],
            values[2],
            values[5],
            sumOfSquaredErrors
        )
    )

    # -------------------------------------------------
    # 1 XOR 0 = 1
    # -------------------------------------------------

    values[1] = 1
    values[2] = 0
    expectedValues[5] = 1

    activateNetwork(
        weights,
        values,
        thresholds
    )

    sumOfSquaredErrors = calculateError(
        values,
        expectedValues
    )

    print(
        "%8.4f | %8.4f | %8.4f | err: %8.4f"
        % (
            values[1],
            values[2],
            values[5],
            sumOfSquaredErrors
        )
    )

    # -------------------------------------------------
    # 0 XOR 0 = 0
    # -------------------------------------------------

    values[1] = 0
    values[2] = 0
    expectedValues[5] = 0

    activateNetwork(
        weights,
        values,
        thresholds
    )

    sumOfSquaredErrors = calculateError(
        values,
        expectedValues
    )

    print(
        "%8.4f | %8.4f | %8.4f | err: %8.4f"
        % (
            values[1],
            values[2],
            values[5],
            sumOfSquaredErrors
        )
    )


main()