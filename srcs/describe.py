from srcs.data_describer import DataDescriber

import sys

def get_filename() -> str:
    args: list[str] = sys.argv[1:]
        
    if len(args) > 1:
        raise ValueError("More than two arguments have been given.")
        
    if len(args) == 0:
        raise ValueError("Please, provide a csv filename")
    
    filename:str = args[0]
    return filename

def main():

    try:
        filename: str = get_filename()
        data_describer = DataDescriber(filename=filename)
        print(data_describer.df.describe(include="all", exclude = None))
        data_describer.display_describe()
    
    except Exception as e:
        print("Error: ", e)
    

if __name__ == '__main__':
    main()