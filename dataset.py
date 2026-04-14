import os

def get_files(path):
    files = []
    
    for root, dirs, filenames in os.walk(path):
        for file in filenames:
            if file.endswith(".wav"):
                emotion = int(file.split("-")[2])
                
                if emotion in [1, 2]:
                    label = 0
                elif emotion in [5, 6]:
                    label = 1
                else:
                    continue
                
                files.append((os.path.join(root, file), label))
    
    return files