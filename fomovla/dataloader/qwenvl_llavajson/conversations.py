from pathlib import Path
from PIL import Image


def messages(record, image_root):
    views = record['image']
    paths = iter([views] if isinstance(views, str) else views)
    result = []
    for turn in record['conversations']:
        role = {'human': 'user', 'gpt': 'assistant'}[turn['from']]
        content = []
        for index, part in enumerate(turn['value'].split('<image>')):
            if index:
                with Image.open(Path(image_root) / next(paths)) as image:
                    content.append({'type': 'image', 'image': image.convert('RGB')})
            if part:
                content.append({'type': 'text', 'text': part})
        result.append({'role': role, 'content': content})
    if list(paths) or result[-1]['role'] != 'assistant':
        raise ValueError('Invalid image placeholders or missing assistant response')
    return result
