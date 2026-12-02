# Steam Recommender System

## Disclaimers and Notes:

**Disclaimer**: Dataset and libraries are extremely large so a storage size of about **30GB** is required

*Notes*: 

- One other contributor is listed - this is due to another account being used to train the GNN model.
- There exists two other ReadMe Files explaining how to run the testing files. One can be found in the Testing Folder, the other in the Back-End\Methods Folder.
- When pulling from GitHub, some files may not be properly transferred/missing. This can be resolved by manually downloading and placing the files where they should go. This includes .pkl and .pt files for IMF and GNN models. You **do not** have to train the models yourself.

## How to run:

## Backend (First Time Use):
```console
cd .\Back-End\Methods\ 
python -m venv venv
.\venv\Scripts\activate
```

**For a specific version you can also do** 
```console
py -3.xx -m venv venv
.\venv\Scripts\activate
```


**Install Libraries**  
```console
pip install -r requirements.txt
```

**If Issues Downloading Packages From Requirements.txt (Otherwise, Skip this Step)**  
```console
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
pip install Flask
pip install pandas
pip install scipy
pip install -U scikit-learn
pip install implicit
pip install torch_geometric
```

**Run Server** 
```console
py server.py
```


## Frontend (First Time Use):
**Open a Second Terminal**

```console
cd Front-End\
npm install
npm start
```


# Game Recommender Usage Instructions

1. Click search bar to open list of available games (inputs)
    - Type in the search bar to filter games by name, *and/or*
    - Scroll through the dropdown menu to find games, *and*
    - Select games by clicking on each title.

2. Click outside the dropdown to close the menu

3. Click the "Load Recommendations" button to get recommendations

4. Wait for loading bar to indicate completion (disappear)

5. View results:
    - Interact with each modal to see a curated list of 10 games (sorted by method)
    - View summary table with the recommendations of each model

*Note*: Modals can be opened by clicking on the buttons with each model labelled on it. Modals can be closed by clicking the red exit button on the top right of the display. 
