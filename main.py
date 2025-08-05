import json
import torch
from entity.ConvLayer import ConvLayer

def main():
    input_tensor = torch.tensor([
        [[1, 2, 3, 4, 5],
         [5, 4, 3, 2, 1],
         [1, 1, 1, 1, 1],
         [2, 2, 2, 2, 2],
         [0, 0, 0, 0, 0]],

        [[1, 0, 1, 0, 1],
         [0, 1, 0, 1, 0],
         [1, 0, 1, 0, 1],
         [0, 1, 0, 1, 0],
         [1, 0, 1, 0, 1]],

        [[1, 1, 1, 1, 1],
         [2, 2, 2, 2, 2],
         [3, 3, 3, 3, 3],
         [4, 4, 4, 4, 4],
         [5, 5, 5, 5, 5]]
    ], dtype=torch.float32)

    conv = ConvLayer()
    conv.setLayerId(1)
    conv.setInputSize((5, 5))
    conv.setPadding(0)

    weight = torch.tensor([
        [
            [[1, 0, -1], [1, 0, -1], [1, 0, -1]],
            [[0, 1, 0], [0, 1, 0], [0, 1, 0]],
            [[1, 1, 1], [0, 0, 0], [-1, -1, -1]]
        ],
        [
            [[-1, -1, -1], [0, 0, 0], [1, 1, 1]],
            [[1, 0, -1], [1, 0, -1], [1, 0, -1]],
            [[0, -1, 0], [0, -1, 0], [0, -1, 0]]
        ]
    ], dtype=torch.float32)

    bias = torch.tensor([0.0, 1.0], dtype=torch.float32)

    conv.setWeight(weight)
    conv.setBias(bias)

    output = conv.getOutput(input_tensor)

    # Write Circom circuit
    with open("conv_output.circom", "w") as f:
        f.write(conv.getCircomCode())

    # Write input as JSON for witness generation
    with open("conv_input.json", "w") as f:
        json.dump(conv.getInputCode(input_tensor), f, indent=2)

    print("Circom code saved to conv_output.circom")
    print("Input JSON saved to conv_input.json")
    print("output is ", conv.getOutput(input_tensor))

if __name__ == "__main__":
    main()

