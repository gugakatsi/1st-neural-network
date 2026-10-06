# XOR neural network
import random

NUM_INPUT_NODES = 2
NUM_HIDDEN_NODES = 2
NUM_OUTPUT_NODES = 1
NUM_NODES = NUM_INPUT_NODES + NUM_HIDDEN_NODES + NUM_OUTPUT_NODES
ARRAY_SIZE = NUM_NODES + 1
MAX_ITERATIONS = 10
E = 2.71828
LEARNING_RATE = 0.20
TARGET_ERROR = 0.005

def main():
    random.seed(0)
    weights = [[0.0] * ARRAY_SIZE]*ARRAY_SIZE
    values = [0.0] * ARRAY_SIZE
    expectedValues = [0.0] * ARRAY_SIZE
    thresholds = [0.0] * ARRAY_SIZE
    
    print("Neural network 1st")
    connectNodes(weights, thresholds)

    # main loop of program
    fourInARow = 0
    for counter in range(MAX_ITERATIONS):
        # What’s happening here is that the trainingExample function will generate an example of our target function (XOR)
        trainingExample(values, expectedValues, counter)
        activateNetwork(weights, values, thresholds)
        # how close the calculated answer is to the desired/expected value.
        sumOfSquaredErrors = updateWeights(weights, values, expectedValues, thresholds)
        if sumOfSquaredErrors < TARGET_ERROR:
            fourInARow += 1
        else:
            fourInARow = 0
        
        if fourInARow >= 4:
            print("Leaving early, Counter:", counter)
            break
        if counter % 1000 == 0:
            print("Counter:", counter)

    print("End counter:",counter)
    displayNetwork(weights, values, thresholds, expectedValues)


def connectNodes(weights, thresholds):
    # set random connection weights
    for x in range(1, NUM_NODES + 1):
        for y in range(1, NUM_NODES + 1):
            weights[x][y] = (random.randint(0, 200))/100.0
    # set random thresholds
    thresholds[3] = random.uniform(0.0, 2.0)
    thresholds[4] = random.uniform(0.0, 2.0)
    thresholds[5] = random.uniform(0.0, 2.0)

def trainingExample(values, expectedValues, counter):
    if counter%4 == 0:
        values[1] = 1
        values[2] = 1
        expectedValues[5] = 0
    elif counter%4 == 1:
        values[1] = 0
        values[2] = 1
        expectedValues[5] = 1
    elif counter%4 == 2:
        values[1] = 1
        values[2] = 0
        expectedValues[5] = 1
    elif counter%4 == 3:
        values[1] = 0
        values[2] = 0
        expectedValues[5] = 0
    else:
        print("ACK!")
        exit()

def activateNetwork(weights, values, thresholds):
    for hiddenNode in range(1 + NUM_INPUT_NODES, 1 + NUM_INPUT_NODES + NUM_HIDDEN_NODES):
        weightedInput = 0.0
        for inputNode in range(1, NUM_INPUT_NODES + 1):
            weightedInput += weights[inputNode][hiddenNode] * values[inputNode]
        weightedInput += (-1 * thresholds[hiddenNode])
        values[hiddenNode] = 1.0 / 1.0 + pow(E, -weightedInput)
    
    for outputNode in range(1 + NUM_INPUT_NODES + NUM_HIDDEN_NODES, NUM_NODES + 1):
        weightedInput = 0.0
        for inputNode in range(1 + NUM_INPUT_NODES, NUM_INPUT_NODES + NUM_HIDDEN_NODES + 1):
            weightedInput += weights[hiddenNode][outputNode] * values[hiddenNode]
        weightedInput += (-1 * thresholds[outputNode])
        values[outputNode] = 1.0 / 1.0 + pow(E, -weightedInput)

def updateWeights(weights, values, expectedvalues, thresholds): 
    sumOfSquaredErrors = 0.0 
    for outputNode in range(1 + NUM_INPUT_NODES + NUM_HIDDEN_NODES, NUM_NODES+1): 
        absoluteerror = expectedvalues[outputNode] - values[outputNode] 
        sumOfSquaredErrors += pow(absoluteerror, 2); 
        outputErrorGradient = values[outputNode] * (1.0 - values[outputNode]) * absoluteerror 
        for hiddenNode in range(1 + NUM_INPUT_NODES, 1+NUM_INPUT_NODES + NUM_HIDDEN_NODES): 
            delta1 = LEARNING_RATE * values[hiddenNode] * outputErrorGradient 
            weights[hiddenNode][outputNode] += delta1 
            hiddenErrorGradient = values[hiddenNode] * (1 - values[hiddenNode]) * outputErrorGradient * weights[hiddenNode][outputNode]
            for inputNode in range(1, NUM_INPUT_NODES + 1): 
                delta2 = LEARNING_RATE * values[inputNode] * hiddenErrorGradient 
                weights[inputNode][hiddenNode] += delta2 
                thresholdDelta = LEARNING_RATE * -1 * hiddenErrorGradient; 
                thresholds[hiddenNode] += thresholdDelta; # update each weighting for the theta delta3 = LEARNINGRATE * -1 * outputErrorGradient; thresholds[outputNode] += delta3; return sumOfSquaredErrors
        # update each weighting for the theta 
        delta3 = LEARNING_RATE * -1 * outputErrorGradient; 
        thresholds[outputNode] += delta3

    return sumOfSquaredErrors



def displayNetwork(weights, values, thresholds, expectedValues): 
    values[1] = 1 
    values[2] = 1 
    expectedValues[5] = 0 
    activateNetwork(weights, values, thresholds) 
    sumOfSquaredErrors = updateWeights(weights, values, expectedValues, thresholds) 
    print("%8.4f | %8.4f | %8.4f | err: %8.4f" % (values[1], values[2], values[5], sumOfSquaredErrors)); 
    values[1] = 0 
    values[2] = 1 
    expectedValues[5] = 1 
    activateNetwork(weights, values, thresholds) 
    sumOfSquaredErrors = updateWeights(weights, values, expectedValues, thresholds) 
    print("%8.4f | %8.4f | %8.4f | err: %8.4f" % (values[1], values[2], values[5], sumOfSquaredErrors)); 
    values[1] = 1 
    values[2] = 0 
    expectedValues[5] = 1 
    activateNetwork(weights, values, thresholds) 
    sumOfSquaredErrors = updateWeights(weights, values, expectedValues, thresholds) 
    print("%8.4f | %8.4f | %8.4f | err: %8.4f" % (values[1], values[2], values[5], sumOfSquaredErrors)); 
    values[1] = 0 
    values[2] = 0 
    expectedValues[5] = 0 
    activateNetwork(weights, values, thresholds) 
    sumOfSquaredErrors = updateWeights(weights, values, expectedValues, thresholds) 
    print("%8.4f | %8.4f | %8.4f | err: %8.4f" % (values[1], values[2], values[5], sumOfSquaredErrors));


main()
