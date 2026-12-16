## Generating Test Data 

1. Make sure you're in the scripts directory (i.e., suite2p/scripts). 
2. Run `OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES="" python generate_test_data.py`. 
This will generate test data using the CPU. The generated test data will be in the directory data/test_outputs. Note that this will overwrite the test_outputs directory.
