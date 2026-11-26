"""
In Deep Learning, mostly do floating point operations of vectors or matrices. 

For faster training and deployment execution, these operations should be performed on GPUs. But the normal numpy arrays of python can't live on GPU. For this, tensors are used to create matrices and vectors for DL instead, as they can live on GPU. 

In python, there are two most common libraries used for initialising and doing operations on tensors— Pytorch and Tensorflow. In research, learning, pytorch is the mostly used library and we are going to use this library for now. Tensorflow is mostly used in production.
"""
import torch

tensor_1 = torch.tensor([1., 2., 3.], dtype=torch.float32) # Initialising a 1d tensor (vector) 

tensor_2 = torch.tensor([[1., 2., 3.], [4., 5.,  6.]], dtype=torch.float32) # Initialising a multi-dimensional tensor (matrix, if dimension is 2d) 

# For transferring the tensor to the GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # Or can just write "cuda" in strings inside .device() if you are sure you have a cuda GPU

tensor_2_on_gpu = tensor_2.to(device) 

# Let's explore some common operations on tensors

# Shape and size of the tensor
tensor_2_shape = tensor_2.shape
# tensor_2_shape = (2, 3) 

tensor_3 = torch.tensor([[2., 3.], [2., 3.], [2., 3.]], dtype=torch.float32) 
tensor_4 = torch.tensor([[3., 2.], [32., 45.]], dtype=torch.float32) 

# Tensor Multiplication
Multiplication_tensor_2_3 = torch.matmul(tensor_2, tensor_3) 

# Tensor concatenation
Concatenated_tensor_1_3 = torch.cat((tensor_2, tensor_4), dim=-1) 
"""
Concat_tensor_1_2:
Tensor([[1., 2., 3., 3., 2.], 
        [4., 5., 6., 32., 45.]]) 
"""

# Tensor stacking
stacked_tensor_2_2 = torch.stack((tensor_2, tensor_2), dim=1) 
"""
stacked_tensor_2_2:
Tensor([[[1., 2., 3.], 
         [4., 5., 6.]], 
         [[1., 2., 3.], 
         [4., 5., 6.]]]) 
"""