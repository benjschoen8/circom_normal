import torch
import json
from entity.BaseLayer import BaseLayer

class ConvLayer(BaseLayer):
    def __init__(self):
        super().__init__()
        self.layerId = None
        self.weight = None  # Tensor [out_channels, in_channels, k, k]
        self.bias = None    # Tensor [out_channels]
        self.inputSize = None  # Tuple (H, W)
        self.padding = 0

    def getLayerId(self):
        return self.layerId

    def setLayerId(self, layerId):
        self.layerId = layerId

    def getLayerType(self):
        return "Conv"

    def getInputName(self):
        return f"{self.getLayerType()}_{self.getLayerId()}_input"

    def getWeightName(self):
        return f"{self.getLayerType()}_{self.getLayerId()}_weight"

    def getBiasName(self):
        return f"{self.getLayerType()}_{self.getLayerId()}_bias"

    def getInChannels(self):
        return self.weight.shape[1] if self.weight is not None else None

    def getOutChannels(self):
        return self.weight.shape[0] if self.weight is not None else None

    def getKernelSize(self):
        return self.weight.shape[2] if self.weight is not None else None

    def getInputSize(self):
        return self.inputSize

    def getWeight(self):
        return self.weight

    def getBias(self):
        return self.bias

    def getPadding(self):
        return self.padding

    def setWeight(self, value):
        self.weight = value

    def setBias(self, value):
        self.bias = value

    def setInputSize(self, value):
        self.inputSize = value

    def setPadding(self, value):
        self.padding = value

    def getBiasSize(self):
        return self.bias.shape[0] if self.getBias() is not None else 0

    def getWeightSize(self):
        return self.weight.numel() if self.getWeight() is not None else 0

    def getOutputSize(self):
        H, W = self.getInputSize()
        k = self.getKernelSize()
        pad = self.getPadding()
        OH, OW = H - k + 1 + 2 * pad, W - k + 1 + 2 * pad
        return (self.getOutChannels(), OH, OW)

    def getOutput(self, input):
        C_out, OH, OW = self.getOutputSize()
        C_in, H, W = input.shape
        k = self.getKernelSize()
        pad = self.getPadding()
        output = torch.zeros((C_out, OH, OW))

        for oc in range(C_out):
            for i in range(OH):
                for j in range(OW):
                    val = 0.0
                    for ic in range(C_in):
                        for ki in range(k):
                            for kj in range(k):
                                xi = i + ki - pad
                                xj = j + kj - pad
                                if 0 <= xi < H and 0 <= xj < W:
                                    val += input[ic][xi][xj] * self.getWeight()[oc][ic][ki][kj]
                    if self.getBias() is not None:
                        val += self.getBias()[oc]
                    output[oc][i][j] = val
        return output

    def getCircomCode(self):
        H, W = self.getInputSize()
        k = self.getKernelSize()
        pad = self.getPadding()
        C_in = self.getInChannels()
        C_out = self.getOutChannels()
        OH, OW = H - k + 1 + 2 * pad, W - k + 1 + 2 * pad

        lines = [f"// Conv Layer {self.getLayerId()}"]

        for oc in range(C_out):
            for i in range(OH):
                for j in range(OW):
                    expr = []
                    for ic in range(C_in):
                        for ki in range(k):
                            for kj in range(k):
                                xi = i + ki - pad
                                xj = j + kj - pad
                                if xi < 0 or xj < 0 or xi >= H or xj >= W:
                                    inputVal = "0"
                                else:
                                    inputVal = f"{self.getInputName()}[{ic}][{xi}][{xj}]"
                                weightVal = f"{self.getWeightName()}[{oc}][{ic}][{ki}][{kj}]"
                                expr.append(f"({inputVal}) * ({weightVal})")

                    sumExpr = " + ".join(expr)
                    if self.getBias() is not None:
                        sumExpr += f" + {self.getBiasName()}[{oc}]"
                    outName = f"{self.getLayerType()}_{self.getLayerId()}_output[{oc}][{i}][{j}]"
                    lines.append(f"{outName} <== {sumExpr};")

        return "\n".join(lines)

    def getInputCode(self, inputTensor):
        """
        Returns a dictionary that can be converted to Circom input JSON.
        Assumes inputTensor is a torch tensor with shape [C_in, H, W]
        """
        return {
            self.getInputName(): inputTensor.tolist(),
            self.getWeightName(): self.getWeight().tolist(),
            self.getBiasName(): self.getBias().tolist() if self.getBias() is not None else []
        }

