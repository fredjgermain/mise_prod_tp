''' 
TODO 

Test parsing cli arguments and type conversion for cli arguments using json.load(v)? 
''' 
import json
import sys
import argparse


def parse_cli_options() -> dict:
    def parse_value(value):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value

    unknown = sys.argv[1:]
    config = {}

    for i in range(0, len(unknown), 2):
        key = unknown[i].lstrip("-")
        value = unknown[i + 1] if i + 1 < len(unknown) else None

        config[key] = parse_value(value) if value is not None else None
    return config 


def parse_cli_options(argv: list[str] | None = None) -> dict:
    '''["--start", "2025-04-01", "--flag", "--n", "5"] -> {"start": "2025-04-01", "flag": None, "n": 5}'''
    def parse_value(value: str):
        try:
            return json.loads(value)          # "5" -> 5, "0.3" -> 0.3, "true" -> True
        except json.JSONDecodeError:
            return value                      # "2025-04-01" and other text stay strings

    tokens = sys.argv[1:] if argv is None else argv
    config = {}
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if not token.startswith("--"):
            raise SystemExit(f"value '{token}' has no --option before it")
        key = token.removeprefix("--")

        has_value = i + 1 < len(tokens) and not tokens[i + 1].startswith("--")
        config[key] = parse_value(tokens[i + 1]) if has_value else None
        i += 2 if has_value else 1
    return config



def main():
    print(parse_cli_options())
    # parser = argparse.ArgumentParser() 
    # args, extra = parser.parse_known_args()          # extra = ['--key1', 'value1', '--key2', 'value2']

    # def pairs_to_dict(tokens: list[str]) -> dict[str, str]:
    #     if len(tokens) % 2 or not all(t.startswith("--") for t in tokens[::2]):
    #         raise SystemExit(f"expected --key value pairs, got {tokens}")
    #     return {k.removeprefix("--").replace("-", "_"): v for k, v in zip(tokens[::2], tokens[1::2])}

    # overrides = pairs_to_dict(extra)                 # {'key1': 'value1', 'key2': 'value2'}


if __name__ == "__main__": 
    sys.exit(main()) 



# def cli_options_to_dict() -> dict:
#     '''takes options from cli command, returns dictionary {<opt>:value pairs}''' 
#     options = sys.argv[1:]
#     result = dict(zip(options[::2], options[1::2]))
    
#     result = {
#         key.lstrip("-"): parse_value(value)
#         for key, value in result.items()
#     }

#     return result


# def main(): 
#     print(parse_cli_options()) 
#     # unknown = sys.argv[1:]
#     # config = {}

#     # for i in range(0, len(unknown), 2):
#     #     key = unknown[i].lstrip("-")
#     #     value = unknown[i + 1] if i + 1 < len(unknown) else None

#     #     config[key] = parse_value(value) if value is not None else None

#     # print(config)


# def main():
#     parser = argparse.ArgumentParser()

#     args, unknown = parser.parse_known_args()

#     config = {}


#     for key, value in zip(unknown[::2], unknown[1::2]):
#         config[key.lstrip("-")] = value

#     print(config)
#     print(args)

