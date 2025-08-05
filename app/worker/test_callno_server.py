from step_processor import get_uuid

list_a = ["I210.4/27-2","I210.4/28-2","I210.4/21-2","I210.4/20=3"]
for i in list_a:
    res = get_uuid(i)
    print(f"callno:{i}, uuid:{res}")