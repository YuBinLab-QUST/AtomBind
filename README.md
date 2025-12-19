# AtomBind

Multimodal information-driven heterogeneous graph neural networks for protein-ligand binding affinity prediction

This model is designed for protein-ligand binding affinity prediction. It leverages multimodal information and heterogeneous graph neural networks to effectively capture the complex interactions between proteins and ligands, thereby improving the accuracy of binding affinity prediction. The flowchart is shown in Fig1.jpg.

## Environment Installation

To run this model, the following dependencies need to be installed:

- Python 3.x
- pandas
- numpy
- scipy
- networkx
- torch
- torch_geometric
- dgl
- rdkit
- tqdm
- pytz
- scikit-learn
- numba

You can install these dependencies using pip:
```bash
pip install pandas numpy scipy networkx torch torch_geometric dgl rdkit-pypi tqdm pytz scikit-learn numba
```

## Usage

### Getting Raw Data

The raw data required for the model is derived from the PDBbind database, which can be accessed via the website: [http://pdbbind.org.cn/](http://pdbbind.org.cn/). The data includes information about protein-ligand complexes and their corresponding binding affinities. The processed training, validation, and test datasets are expected to be in the following paths:
- Training data: `/root/hsy/AtomBind/dataset/train_aff.csv`
- Validation data: `/root/hsy/AtomBind/dataset/val_aff.csv`
- CASF2016 test data: `/root/hsy/AtomBind/dataset/casf2016_aff.csv`
- CSAR-HIQ test data: `/root/hsy/AtomBind/dataset/csarhiq_aff.csv`

### Preprocessing Raw Data

The preprocessing step involves converting the protein-ligand complex data into graph structures suitable for the model, handled by the code in `graph_constructor.py`. 

### Model Training

To train the model, run the `train.py` script:
```bash
python train.py
```

The training process involves the following steps:
1. Loading the training and validation datasets.
2. Setting up data loaders.
3. Initializing the `AtomBind` model, optimizer, scheduler, and loss function.
4. Training the model for 200 epochs:
5. Saving the final model based on the validation CORR metri.
6. Saving training results in a CSV file with a timestamp.

### Model Testing

To test the model on the CASF2016 dataset, run:
```bash
python test_casf2016.py
```

To test on the CSAR-HIQ dataset, run:
```bash
python test_csarhiq.py
```

The testing process:
1. Loads the trained model from the specified path.
2. Processes the test dataset using `GraphDataset` and `DataLoader`.
3. Computes evaluation metrics (c_index, RMSE, MAE, SD, CORR) on the test set.
4. Saves the predicted and actual binding affinities in a CSV file.

## Notes

- The model uses CUDA for acceleration if available (specified via `CUDA_VISIBLE_DEVICES`).
- Hyperparameters such as batch size, learning rate, number of epochs, and distance threshold can be adjusted in `train.py` and `GraphDataset` initialization.
- The distance threshold for constructing interaction graphs is set to 5Å by default, which can be modified based on specific requirements.
- For any questions or issues, please contact us via email: heshiyue1999@163.com.