import numpy as np

def simple_conv2d(input_matrix: np.ndarray, kernel: np.ndarray, padding: int, stride: int):
    input_height, input_width = input_matrix.shape
    kernel_height, kernel_width = kernel.shape

    padded_input = np.pad(input_matrix,pad_width=padding, mode='constant')
    
    #size of output_matrix:
    # height = (input_height - kernel_height + 2*padding)//stride + 1

    output_matrix = np.zeros(((input_height - kernel_height + 2*padding)//stride + 1, (input_width - kernel_width + 2*padding)//stride + 1))
    
    for i in range(len(output_matrix)):
        for j in range(len(output_matrix[0])):
            local_matrix = padded_input[i*stride:i*stride + kernel_height, j*stride:j*stride + kernel_width]
            output_matrix[i][j] = np.sum(local_matrix*kernel)
    return output_matrix
