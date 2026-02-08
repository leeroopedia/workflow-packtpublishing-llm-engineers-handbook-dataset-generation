"""Custom output parsers for handling LLM JSON responses."""

from langchain.output_parsers import PydanticOutputParser


class ListPydanticOutputParser(PydanticOutputParser):
    """Parser that handles JSON arrays of Pydantic objects.

    Extends the standard PydanticOutputParser to support responses that
    are JSON arrays (lists) of objects, not just single objects. This is
    necessary because the LLM returns multiple dataset samples per prompt.
    """

    def _parse_obj(self, obj: dict | list):
        if isinstance(obj, list):
            return [
                super(ListPydanticOutputParser, self)._parse_obj(item)
                for item in obj
            ]
        else:
            return super(ListPydanticOutputParser, self)._parse_obj(obj)
