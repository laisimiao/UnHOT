# UnHOT
The official implementation for the paper: "**UnHOT: Towards simple and unifed hyperspectral object tracking**"

<p align="center">
  <img width="85%" src="https://github.com/laisimiao/UnHOT/blob/main/assets/framework.png" alt="Framework"/>
</p>

## Logs
:rocket: Update Models and Results (2025/04/11)  
[Models & Raw Results & Toolkit](https://drive.google.com/drive/folders/1Z-YMNm3WO2p85bvEf1yv0EmtSBTVK48p?usp=sharing) [Google Driver]  
[Models & Raw Results & Toolkit](https://pan.baidu.com/s/1OIYWVTT6JWwJZSwSFhKBgQ) [Baidu Driver: iiau]  
[Models & Raw Results & Toolkit](https://pan.quark.cn/s/ac87794a5ebc) [Quark Driver: KZrv]


## Highlights
### :star2: New Unified Band-invariant Hyperspectral Object Tracking Framework  
UnHOT is a simple, neat, high-performance **unified and efficient band-invariant hyperspectral tracking framework** for xxx. UnHOT can serve as a strong baseline for further research.  

| Tracker     | HOTC (AUC) | IMEC25 (AUC) | HOT2023 (AUC) | HOT2024(AUC) |
|:-----------:|:------------:|:-----------:|:-----------------:|:-----------:|
| UnHOT-T224 | 67.9         | 74.6        | 63.9              | 56.1        |
| UnHOT-S224 | 69.7         | 75.1        | 64.7              | 58.5        |
| UnHOT-B224 | 70.6         | 75.5        | 67.0              | 60.2        |

## Install the environment
-Training Env: PyTorch2.1.1+cuda11.8+Python3.9  
-Test Env: PyTorch1.9.1+cuda10.2+Python3.7

 


**Option1**: Use the Anaconda (CUDA 11.8)
```bash
conda create -n unhot python=3.9
conda activate unhot
bash install.sh
```
  
And we strongly recommend installing torch/torchvision/ manually by:  
```bash
# Download torch from: https://download.pytorch.org/whl/cu118/torch-2.1.1%2Bcu118-cp39-cp39-linux_x86_64.whl
pip install torch-2.1.1%2Bcu118-cp39-cp39-linux_x86_64.whl

# Download torchvision from: https://download.pytorch.org/whl/cu118/torchvision-0.16.1%2Bcu118-cp39-cp39-linux_x86_64.whl
pip install torchvision-0.16.1%2Bcu118-cp39-cp39-linux_x86_64.whl
```


## Set project paths
Run the following command to set paths for this project
```
python tracking/create_default_local_file.py --workspace_dir . --data_dir ./data --save_dir ./output
```
After running this command, you can also modify paths by editing these two files
```
lib/train/admin/local.py  # paths about training
lib/test/evaluation/local.py  # paths about testing
```

## Data Preparation
prepare the four HOT datasets. It should look like:
   ```
   ${PROJECT_ROOT}
    -- HOTC
        -- train
            |-- automobile
            |-- automobile2
            |-- ...
        -- test
            |-- ball
            |-- basketball
            |-- ...
    -- IMEC25
        -- train
            |-- airplane15
            |-- airplane16
            |-- ...
        -- test
            |-- airplane
            |-- airplane1
            |-- ...
    -- HOT2023
        -- training
            |-- vis
                |-- ...
            |-- rednir
                |-- ...
            |-- nir
                |-- ...
        -- validation
            |-- vis
            |-- rednir
            |-- nir
    -- HOT2024
        -- training
            |-- vis
            |-- rednir
            |-- nir
        -- validation
            |-- vis
            |-- rednir
            |-- nir
   ```

## Training
Download pre-trained `UnHOT_SOT_b224.pth.tar` from above driver link and put it under `$PROJECT_ROOT$/pretrained_models` . Then  

```
# Our Training Machine: 2x3090
bash xtrain.sh
```

Replace `--config` with the desired model config under `experiments/unhot`.


## Evaluation
Download the model weights from above driver link  

Put the downloaded weights on `$PROJECT_ROOT$/checkpoints/`  

Change the corresponding values of `lib/test/parameter/unhot.py` to the actual checkpoint paths. Then  

```
# Our Inference Machine: 1x2080ti
bash ytest.sh
```

## Acknowledgments
* Thanks for the [OSTrack](https://github.com/botaoye/OSTrack) and [iTPN](https://github.com/sunsmarterjie/iTPN) library, which helps us to quickly implement our ideas.
 

## Contact
If you have any question, feel free to email laisimiao@mail.dlut.edu.cn. ^_^
