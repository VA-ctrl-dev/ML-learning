"""
In Deep Learning, mostly do floating point operations of vectors or matrices. 

For faster training and deployment execution, these operations should be performed on GPUs. But the normal numpy arrays of python can't live on GPU. For this, tensors are used to create matrices and vectors for DL instead, as they can live on GPU. 

In python, there are two most common libraries used for initialising and doing operations on tensors———Pytorch and Tensorflow. In research, learning and production, pytorch is the mostly used library and we are going to use this library for now. Tensorflow is mostly used for writing boilerplate for small and repetitive models in less time. 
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
Concatenated_tensor_2_4 = torch.cat((tensor_2, tensor_4), dim=-1) 
"""
Concat_tensor_2_4:
Tensor([[1., 2., 3., 3., 2.], 
        [4., 5., 6., 32., 45.]]) 
"""

# Tensor stacking
stacked_tensor_2_2 = torch.stack((tensor_2, tensor_2), dim=0) 
"""
stacked_tensor_2_2:
Tensor([[[1., 2., 3.], 
         [4., 5., 6.]], 
         [[1., 2., 3.], 
         [4., 5., 6.]]]) 
"""

# Tensor shape Manipulation
"""
Rule for manipulation of shapes of a tensor: The product of the previous values of shapes should be equal to the new values of shapes. For example: If you want to convert shape (A, B, C) to (D, E), then A*B*C = D*E. This rule is useful in view() and reshape() methods. 
"""
"""
There are several methods in pytorch to change the shape of a given tensor:
1. reshape(A, B): Change the shape of a tensor with (A, B). 
"""
Tensor_5 = torch.arange(6) # Shape: [6]
Tensor_5_reshaped = Tensor_5.reshape(2, 3) # Shape of resulted tensor: (2, 3).
Tensor_5_reshaped_with_minus_one = Tensor_5.reshape(2, -1) # Resulted tensor shape: (2, 3). -1 automatically chooses the right shape.

"""
2. view(new_dims): It does same thing as that of the reshape() method ,but it requires the tensor to be contiguous in memory so use .contiguous() for making tensor contiguous in memory if it's not. 
"""
Tensor_5_reshaped_with_view = Tensor_5.view(2,3) # Resulted tensor shape: (2, 3)

"""
3. permute(): It changes the position of dimensions of a tensor.
Here's how to find positions of a tensor's shapes:
Shape(a, b, c). This means a is at the position 0, b is at 1 and c is at 2.
"""
Tensor_6 = torch.rand((2, 3, 4), dtype=torch.float32) 

Tensor_6_permuted = Tensor_6.permute(0, 2, 1) # Shape: (2, 4, 3) 

# There are more operations which I like you to explore by yourself. 