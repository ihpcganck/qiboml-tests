import numpy as np
import ast
import json
from collections import Counter

import multiprocessing
import itertools
import os

from qibo.models import Circuit
from qibo.backends import get_backend
from qibo.models import Circuit

from qibo import set_backend, Circuit, gates

from qiboml.interfaces.pytorch import QuantumModel
from qiboml.models.encoding import PhaseEncoding
from qiboml.models.decoding import Probabilities

import matplotlib.pyplot as plt
  
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torchvision.datasets import MNIST
from torchmetrics.functional import f1_score

os.environ["CUDA_VISIBLE_DEVICES"] = ""

'''
parfile = 'margin4.par'
dic = ast.literal_eval(  open(parfile,'r').read() )

ncs = dic['ncs']  # number of classes
Seed = dic['Seed']  # We keep this since this is not actually used!
SkipRNGs = dic['SkipRNGs'] # this is what is used to seed pytorch!
LenTrainPCs = dic['LenTrainPCs']
concurrency = dic['concurrency']
'''

ncs = [2]
Seed = 1
SkipRNGs = [1]
LenTrainPCs = [50]
concurrency = 1


debug_cutoff = 0.0 # to find the occurences of numbers less than a threshold. For debugging

# Inherit from qibo.models.Circuit
class QCNNCircuit(Circuit):
    def __init__(self, nqubits, qcnn_model=None, *args, **kwargs):

        super().__init__(nqubits, *args, **kwargs)

        self.parent = qcnn_model  # Reference to QuantumCNN

    def set_parameters(self, angles):


        print('set_parameters is called!')

        assert False, 'This must be entered a few times!'

        if self.parent is None:
            
            super().set_parameters(angles)
        else:

            self._params = angles
            
            params = list(angles)
            expanded_params = []
            nbits = self.nqubits
            nlayers = self.parent.nlayers
            nparams_layer = self.parent.nparams_layer
            nparams_conv = self.parent.nparams_conv

            for layer in range(nlayers):
                nleft = nbits / (2**layer)
                param_start = layer * nparams_layer
                conv_params = params[param_start : param_start + nparams_conv]
                pool_params = params[
                    param_start + nparams_conv : param_start + nparams_layer
                ]
                pool_params += [-pool_params[2], -pool_params[1], -pool_params[0]]
                expanded_params += conv_params * int(nleft if nleft > 2 else 1)
                expanded_params += pool_params * int(nleft / 2)

            super().set_parameters(expanded_params)

    def get_parameters(self):
        if self.parent is None:
            return super().get_parameters()
        else:
            return self._params


class QuantumCNN:
    """
    Model that implements and trains a variational quantum convolutional network (QCNN) for
    classification tasks.
    The QCNN model was originally proposed in: `arXiv:1810.03787
    <https://arxiv.org/abs/1810.03787>`_ for the identification of quantum phases.

    Args:
        nqubits (int): number of qubits of the input states. Currently supports powers of 2.
        nlayers (int): number of convolutional and pooling layers.
        nclasses (int): number of classes to be classified. Default setting of 2 (phases).
        params: initial list of variational parameters. If not provided, all parameters
            will be initialized to zero.
        twoqubitansatz (:class:`qibo.models.Circuit`): a two qubit ansatz that can be input by
            the user to form the two qubit ansatz used in the convolutional circuit.

    """

    def __init__(
        self,
        nqubits,
        nlayers,
        nclasses=2,
        params=None,
        twoqubitansatz=None,
        copy_init_state=None,
    ):
        """
        Initializes the QuantumCNN object.

        Args:
            nqubits (int): The number of qubits in the QCNN.
            nlayers (int): The number of layers in the QCNN.
            nclasses (int, optional): The number of classes for the classification task. Defaults to 2.
            params (np.ndarray, optional): The initial parameters for the QCNN. If None, random parameters are generated. Defaults to None.
            twoqubitansatz (qibo.models.circuit.Circuit, optional): A two-qubit ansatz for the convolutional layers. If None, a default ansatz is used. Defaults to None.
            copy_init_state (bool, optional): Whether to copy the initial state for each shot in the simulation. If None, the behavior depends on the backend. Defaults to None.

        Raises:
            ValueError: If nqubits is not larger than 1.
        """
        self.nclasses = nclasses
        self.nqubits = nqubits
        self.nlayers = nlayers
        self.twoqubitansatz = twoqubitansatz

        if copy_init_state is None:
            if "qibojit" in str(get_backend()):
                self.copy_init_state = True
            else:
                self.copy_init_state = False

        if self.twoqubitansatz is None:
            self.nparams_conv = 15
        else:
            self.nparams_conv = len(self.twoqubitansatz.get_parameters())

        self.nparams_pool = 6
        self.nparams_layer = self.nparams_conv + self.nparams_pool
        self.measured_qubits = int(np.ceil(np.log2(self.nclasses)))

        if self.nqubits <= 1:
            raise ValueError("nqubits must be larger than 1")

        self._circuit = self.ansatz(nlayers, params=params)

    def quantum_conv_circuit(self, bits, symbols):
        """
        Internal helper function to construct a single convolutional layer.

        Args:
            bits: list or numpy.array with the qubits that the convolutional layer should apply to.
            symbols: list or numpy.array with the angles to be used in the circuit.
        Returns:
            Circuit for a single convolutional layer
        """
        circuit = Circuit(self.nqubits)
        for first, second in zip(bits[0::2], bits[1::2]):
            circuit += self.two_qubit_unitary([first, second], symbols)

        # check that there are more than 2 qubits to prevent double conv
        if len(bits) > 2:
            for first, second in zip(bits[1::2], bits[2::2] + [bits[0]]):
                circuit += self.two_qubit_unitary([first, second], symbols)
        return circuit

    def quantum_pool_circuit(self, source_bits, sink_bits, symbols):
        """
        Internal helper function to construct a single pooling layer.

        Args:
            source_bits: list or numpy.array with the source qubits for the pooling layer.
            sink_bits: list or numpy.array with the sink qubits for the pooling layer.
            symbols: list or numpy.array with the angles to be used in the circuit.
        Returns:
            Circuit for a single pooling layer
        """
        circuit = Circuit(self.nqubits)
        for source, sink in zip(source_bits, sink_bits):
            circuit += self.two_qubit_pool(source, sink, symbols)
        return circuit

    def ansatz(self, nlayers, params=None):
        """
        Args:
            theta: list or numpy.array with the angles to be used in the circuit.
            nlayers: int number of layers of the varitional circuit ansatz.
        Returns:
            Circuit implementing the QCNN variational ansatz.
        """

        nparams_conv = self.nparams_conv
        nparams_layer = self.nparams_layer

        if params is not None:
            symbols = params
        else:
            symbols = [0. for _ in range(nlayers * nparams_layer)]

        nbits = self.nqubits

        qubits = [_ for _ in range(nbits)]
        circuit = QCNNCircuit(self.nqubits, self)
        for layer in range(nlayers):
            conv_start = int(nbits - nbits / (2**layer))
            pool_start = int(nbits - nbits / (2 ** (layer + 1)))
            param_start = layer * nparams_layer
            circuit += self.quantum_conv_circuit(
                qubits[conv_start:], symbols[param_start : param_start + nparams_conv]
            )
            circuit += self.quantum_pool_circuit(
                qubits[conv_start:pool_start],
                qubits[pool_start:],
                symbols[param_start + nparams_conv : param_start + nparams_layer],
            )

        return circuit

    def one_qubit_unitary(self, bit, symbols):
        """
        Internal helper function to make a circuit enacting a rotation of the bloch sphere about the X,
        Y and Z axis, that depends on the values in `symbols`.

        Args:
            bit: the qubit to apply the one-qubit unitaries to
            symbols: length 3 array containing the parameters
        Returns:
            Circuit containing the unitaries added to the specified qubit.
        """
        circuit = Circuit(self.nqubits)
        circuit.add(gates.RX(bit, symbols[0]))
        circuit.add(gates.RY(bit, symbols[1]))
        circuit.add(gates.RZ(bit, symbols[2]))

        return circuit

    def two_qubit_unitary(self, bits, symbols):
        """
        Internal helper function to create a circuit consisting of two qubit unitaries.

        Args:
            bits: the two qubits to apply the unitaries to
            symbols: length 15 array containing the parameters
        Returns:
            Circuit containing the unitaries added to the specified qubits.
        """

        circuit = Circuit(self.nqubits)

        if self.twoqubitansatz is None:
            circuit += self.one_qubit_unitary(bits[0], symbols[0:3])
            circuit += self.one_qubit_unitary(bits[1], symbols[3:6])
            circuit.add(gates.RZZ(bits[0], bits[1], symbols[6]))
            circuit.add(gates.RYY(bits[0], bits[1], symbols[7]))
            circuit.add(gates.RXX(bits[0], bits[1], symbols[8]))

            circuit += self.one_qubit_unitary(bits[0], symbols[9:12])
            circuit += self.one_qubit_unitary(bits[1], symbols[12:])

        else:
            circuit.add(self.twoqubitansatz.on_qubits(bits[0], bits[1]))

            print('we call set_parameters in two_qubit_unitary!')

            circuit.set_parameters(symbols[0 : self.nparams_conv])

        return circuit

    def two_qubit_pool(self, source_qubit, sink_qubit, symbols):
        """
        Internal helper function to create a circuit to do a parameterized 'pooling' operation with controlled unitaries, which
        attempts to reduce entanglement down from two qubits to just one.

        Args:
            source_qubit: the control qubit.
            sink_qubit: the target qubit for the controlled unitaries.
            symbols: array with 6 elements containing the parameters.
        Returns:
            Circuit containing the unitaries added to the specified qubits.
        """
        pool_circuit = Circuit(self.nqubits)
        sink_basis_selector = self.one_qubit_unitary(sink_qubit, symbols[0:3])
        source_basis_selector = self.one_qubit_unitary(source_qubit, symbols[3:6])
        pool_circuit += sink_basis_selector
        pool_circuit += source_basis_selector
        pool_circuit.add(gates.CNOT(source_qubit, sink_qubit))
        pool_circuit += sink_basis_selector.invert()

        return pool_circuit

dataset = MNIST("./", download=True)

def form_abs_path(nc,LenTrainPC,SkipRNG):
  return 'Results' + '/' + 'nc%d'%nc + '/' + 'LenTrainPC%d'%LenTrainPC + '/' + 'SkipRNG%d'%SkipRNG

def form_file_stem(nc,LenTrainPC,SkipRNG):
  return 'nc%d-LenTrain%d-SkipRNG%d'%(nc,LenTrainPC,SkipRNG)


def one_instance(nc,LenTrainPC,SkipRNG):

  cl = [i for i in range(nc)]
  print('cl is ',cl)

  abs_path = form_abs_path(nc,LenTrainPC,SkipRNG)

  file_stem = form_file_stem(nc,LenTrainPC,SkipRNG)

  print('abs_path is ',abs_path)
  print('file_stem is ',file_stem)

  os.makedirs(abs_path, exist_ok=True)
  json_filename = abs_path + '/' + file_stem + '.json'

  torch.manual_seed(SkipRNG)

  dics = {} # a dictionary of dictionaries

  indices = [ i for i, d in enumerate(dataset) if d[1] in cl ]

  csize = LenTrainPC # nsamples per digit
  dsize = nc*csize # data size for train or test
  
  # There are 4 arrays to create: traindata, trainlabels, testdata, testlabels
  # Extract info using indices, slice, and reshape
  # Since we take the first portion, there is no guarantee that all labels are of the same size, 
  # but it should be OK if they are of almost equal numbers
  
  # traindata, testdata = dataset.data[indices][:2*dsize].double().view(2, dsize, 1, 28, 28)
  x = torch.stack( [ dataset.data[i] for i in indices[:2*dsize] ] ).double()
  x = x.view(2,dsize,1,28,28)
  traindata, testdata = x[0], x[1]

  lentraindata = len(traindata)
  lentestdata = len(testdata)
  print('')
  print('type(traindata) is ',type(traindata))
  print('traindata.shape is ',traindata.shape)
  print('type(testdata) is ',type(testdata))
  print('testdata.shape is ',testdata.shape)
  print('lentraindata= %d, lentestdata= %d'%(lentraindata,lentestdata))
  
  # trainlabels, testlabels = dataset.targets[indices][:2*dsize].double().view(2, dsize)
  x = torch.stack( [ dataset.targets[i] for i in indices[:2*dsize] ] ).double()
  x = x.view(2, dsize)
  trainlabels, testlabels = x[0], x[1]

  lentrainlabels = len(trainlabels)
  lentestlabels = len(testlabels)
  print('')
  print('type(trainlabels) is ',type(trainlabels))
  print('trainlabels.shape is ',trainlabels.shape)
  print('type(testlabels) is ',type(testlabels))
  print('testlabels.shape is ',testlabels.shape)
  print('lentrainlabels= %d, lentestlabels= %d'%(lentrainlabels,lentestlabels))
  
  # confusion matrix stat: count the sizes of different labels
  inttrainlabels = trainlabels.int().tolist()
  inttestlabels = testlabels.int().tolist()
  
  trainlabelsdic = Counter(inttrainlabels)  # given a list, we get a dictionary of the stats about frequencies
  testlabelsdic = Counter(inttestlabels)
  print('')
  print('This concerns the sum of rows in the confusion table')
  print('inttrainlabels= ',inttrainlabels)
  print('inttestlabels= ',inttestlabels)
  print('')
  print('trainlabelsdic= ',trainlabelsdic)
  print('testlabelsdic= ',testlabelsdic)
  
  trainimages = [dataset[i][0] for i in indices][:dsize]
  testimages = [dataset[i][0] for i in indices][dsize:2*dsize]
  
  lentrainimages = len(trainimages)
  lentestimages = len(testimages)
  print('lentrainimages= %d, lentestimages= %d'%(lentrainimages,lentestimages))
  
  # transform labels into natural ordering: eg. if the labels are [1, 2, 7], we will treat them as [ 0 (for 1), 1 (for 2), 2 for (7) ]
  sorted_elements = sorted ( set(inttrainlabels))
  print('sorted_elements is ',sorted_elements)
  
  # a dictionary for reverse operation
  inverse_sorted_elements = { v: i for  i,v in enumerate(sorted_elements)}
  print('')
  print('inverse_sorted_elements is ',inverse_sorted_elements)
  
  # inttrainlabels_seq = [inverse_sorted_elements(v) for   v in inttrainlabels]
  inttrainlabels_seq = [inverse_sorted_elements[v] for   v in inttrainlabels]
  print('')
  print('inttrainlabels_seq is ',inttrainlabels_seq)
  
  inttestlabels_seq = [inverse_sorted_elements[v] for v in inttestlabels]
  print('')
  print('inttestlabels_seq is ',inttestlabels_seq)
  
  inttrainlabels_seq = torch.tensor(inttrainlabels_seq,dtype=torch.long)
  print('')
  print('inttrainlabels_seq is ',inttrainlabels_seq)
  
  inttestlabels_seq = torch.tensor(inttestlabels_seq,dtype=torch.long)
  print('')
  print('inttestlabels_seq is ',inttestlabels_seq)
  
  # we can define a classical image encoder
  # composed of a combination of convolutional, pooling and linear layers
  
  # number of extracted output features
  n_out_features = 2
  
  class ImageEncoder(nn.Module):
      def __init__(self):
          super().__init__()
          self.conv1 = nn.Conv2d(1, 3, 3)
          self.pool = nn.MaxPool2d(2, 2)
          self.fc1 = nn.Linear(3 * 13 * 13, 32)
          self.fc2 = nn.Linear(32, n_out_features)
  
      def forward(self, x):
          x = self.pool(F.relu(self.conv1(x)))
          x = torch.flatten(x) 
          x = F.relu(self.fc1(x))
          x = self.fc2(x)
          return x
  
  # we cast the layer to double precision, as this is the 
  # default dtype used in qiboml, and more in general 
  # for quantum simulation
  # this could could also be achieved by setting the torch 
  # default dtype at the beginning with `torch.set_default_dtype(torch.float64)`
  img_encoder = ImageEncoder().double()
  
  
  # then we build the quantum model, that will
  # act as a classification layer on top of the
  # classical image encoder
  
  # let's set the qibo global backend with the one we like,
  # e.g. pytorch 
  set_backend(backend="qiboml", platform="pytorch")
  
  # we prepare a quantum encoder to encode the 
  # classical data in a quantum circuit
  # the number of qubits has to be equal to the number of
  # features extracted on the preceding layer, i.e. the
  # outputs of the image encoder
  nqubits = n_out_features
  encoding = PhaseEncoding(nqubits=nqubits)
  
  # we construct a trainable parametrized circuit
  # that is the core of our quantum model
  
  # Construct QCNN
  qcnn_model = QuantumCNN(nqubits=nqubits, nlayers=1, nclasses=nc)
  circuit = qcnn_model._circuit
  print("Trainable Circuit:")
  circuit.draw()
  
  # and finally we need a decoder to decode the quantum
  # information and extract the classical predictions,
  # for instance the expectation value calculation
  
  decoding = Probabilities(nqubits=nqubits)
  
  # we can then build the complete quantum model
  q_model = QuantumModel(
      circuit_structure = [encoding,   circuit],
      decoding=decoding
  )
  
  # Since we are using an angular encoding, it is better to
  # make sure that the output of the img_encoder are meaningful
  # angles. To do so we can define a custom torch activation
  # that rescales everything in the interval (-pi, pi)
  
  class PiTanh(nn.Module):
  
      def forward(self, x):
          # we first rescale x to avoid the risk
          # of saturating the tanh too often and, thus,
          # producing always the same angle
          # x = x / x.max()
  
          x = x/ ( torch.max(    torch.abs(  x) ))
  
          # then we just apply the tanh and rescale by pi
          return np.pi * F.tanh(x)
  
  activation = PiTanh().double()
  
  # Finally, the complete hybrid classical-quantum pipeline can
  # be built by stacking the different components in a 
  # torch.nn.Sequential as usual
  model = nn.Sequential(
      img_encoder,
      activation,
      q_model,
  )
  
  print(model)
  
  def interval_loss(preds: torch.Tensor, labels: torch.Tensor, n_classes: int) -> torch.Tensor:
      """
      Compute loss by measuring squared error between predictions and the target interval centers.
  
      Args:
          preds: Tensor of shape [batch_size], real values in [-1, 1]
          labels: LongTensor of shape [batch_size], values in {0, ..., n_classes-1}
          n_classes: Number of total classes (integer)
  
      Returns:
          torch scalar loss
      """
      # Compute centers of n_classes intervals in [-1, 1]
      # centers: [-1 + Δ/2, ..., 1 - Δ/2], Δ = 2 / n_classes
      delta = 2.0 / n_classes
      class_centers = torch.linspace(-1 + delta / 2, 1 - delta / 2, steps=n_classes, device=preds.device)
  
      target_centers = class_centers[labels]  # shape [batch_size]
  
      # MSE between prediction and corresponding center
      loss = torch.mean((preds - target_centers) ** 2)
      return loss

  # from full probabilities we get marginal probabilities using measured_qubits
  def measuredq_mprob(probs, nqubits, measured_qubits):
    mprobs = Counter()
  
    for idx, prob in enumerate(probs):
        full_bits = format(idx, f"0{nqubits}b")  # Full binary representation
        measured_bits = ''.join(full_bits[q] for q in measured_qubits)
        mprobs[measured_bits] += prob
    return mprobs
  
  # compute expectations
  def measuredq_expect(mprobs, measured_qubits):
      # eigenvalues = {0: 0.0, 1: 1.0} # for binary strings
      eigenvalues = {0: 1.0, 1: -1.0} # Z measurement: 0 maps to 1, 1 maps to -1
  
      ez_list = torch.zeros(len(measured_qubits), dtype=torch.float64)
  
      for bitstring, prob in mprobs.items():
          for i, _ in enumerate(measured_qubits):
              if bitstring[i] == '0':
                  ez_list[i] += prob*eigenvalues[0] # eigenvalues[0] return the value associated with the key=0
              elif bitstring[i] == '1':
                  ez_list[i] += prob*eigenvalues[1]  
              else:
                  assert False, 'Must be either 0 or 1'
      return ez_list
  
  # now we can train the model as we would do
  # with any other pytorch model
  
  # let's use the torch.optim.Adam optimizer
  optimizer = Adam(model.parameters())

  # we are going to train for 5 epochs
  losses = []
  for iter_n in range(10):
      # reshuffle the data before each epoch
      
      permutation = torch.randperm(len(traindata))
  
      totaln = 0
      halfn = 0
      for x, y in zip(traindata[permutation], inttrainlabels_seq[permutation]):
        optimizer.zero_grad()
        # get the predictions
        out = model(x)

        '''
        # useless: to print the state
        c = circuit()
        print('c = ',c)

 
        print('')
        print('out is ')
        print(out.tolist())
        '''

        measured_qubits = [0]  # Temporary solution

        mprobs = measuredq_mprob(out, nqubits, measured_qubits)

        expects = measuredq_expect(mprobs, measured_qubits)
        if expects.item() < debug_cutoff:
          halfn += 1
        totaln += 1

        '''
        print('expects is ')
        print(expects.tolist())
        '''
 
        loss = interval_loss(expects.view(1,),y.view(1,),nc)
        loss.backward()

        # update the parameters
        optimizer.step()
        losses.append(loss.item())
      print('iter_n,halfn,totaln= ',iter_n,halfn,totaln)
  
  # we can plot the training loss over the epochs
  plt.plot(range(len(losses)), losses)
  plt.ylabel("Loss")
  plt.xlabel("Iteration")
  # for reference we calculate the average loss obtained for
  # the last 20 predictions after training
  print(f"Final Loss: {sum(losses[-20:])/20}")
  
  # F1 score
  print('')
  print('NOW WE DO TESTING!')
  print('')
  
  bins = np.linspace(-1, 1, num=nc+1)  # nc classes →  (nc+1) edges
  with torch.no_grad():
      # predictions = torch.as_tensor([F.sigmoid(model(x)) for x in test_data])
  
      totaln = 0
      halfn = 0
      prediction_list = []
      for x in testdata:
        probs = model(x)
        mprobs = measuredq_mprob(probs, nqubits, measured_qubits)
        expects = measuredq_expect(mprobs, measured_qubits)
        if expects.item() < debug_cutoff:
          halfn += 1
        totaln += 1
        prediction_list.append(expects)

      print('TEST: halfn,totaln= ',halfn, totaln)
      print('prediction_list is ',prediction_list)
      prediction = torch.tensor(prediction_list, dtype=torch.float64)
      bins_tensor = torch.tensor(bins, dtype=prediction.dtype)
      prediction = torch.bucketize(prediction, bins_tensor) - 1

      print('prediction is')
      print(prediction)
  
      trained_f1 = f1_score(prediction, inttestlabels_seq, task="multiclass", num_classes=nc, average='micro').item()
  
      # print(f"Trained F1 score: {f1_score(predictions, test_targets, task="binary")}")
      print("Trained F1:", trained_f1)

      train_dic = {'TRAIN': {'Circuit': 'qcnn-margin4', 'nc': nc, 'LenTrainPC': LenTrainPC, 'SkipRNG': SkipRNG }}
      dics.update(train_dic)
      res_dic = { 'METRIC': { 'Loss': losses[-1],  'TestAccuracy': trained_f1 }}
      dics.update(res_dic)

      # it seems it has to be here!
      with open(json_filename,'w') as jf:
        json.dump(dics, jf, indent=2)
  
def main_mod(nc,LenTrainPC,SkipRNG):
  sema.acquire()
  one_instance(nc,LenTrainPC,SkipRNG)
  sema.release()

sema = multiprocessing.Semaphore(concurrency)

print('ncs is ',ncs)
print('LenTrainPCs is ',LenTrainPCs)
print('SkipRNGs is ',SkipRNGs)

for item in list(itertools.product(*[ncs,LenTrainPCs, SkipRNGs])):
  # print('item is ',item)
  p = multiprocessing.Process(target=main_mod, args = (item))
  p.start()
