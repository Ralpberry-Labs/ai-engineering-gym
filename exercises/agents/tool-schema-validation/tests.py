import copy
from aigym.harness import check

WEATHER = {
    "type": "object",
    "required": ["city"],
    "properties": {
        "city": {"type": "string"},
        "unit": {"type": "string", "enum": ["c", "f"]},
        "days": {"type": "integer", "minimum": 1, "maximum": 14},
        "lat": {"type": "number", "minimum": -90, "maximum": 90},
    },
}


def _same(got, want, what):
    check(isinstance(got, list), f"{what}: return a list of strings, got {type(got).__name__}")
    check(sorted(got) == sorted(want), f"{what}:\n  got : {sorted(got)}\n  want: {sorted(want)}")


def test_valid_call(m):
    """a correct call gives no errors"""
    _same(m.validate({"city": "Oslo", "unit": "c", "days": 3, "lat": 59.9}, WEATHER), [], "valid call")
    _same(m.validate({"city": "Oslo", "lat": 60}, WEATHER), [], "int is a valid number")


def test_missing_required(m):
    """a missing required key is reported at its own path"""
    _same(m.validate({}, WEATHER), ["$.city: required"], "empty arguments")
    _same(m.validate({"unit": "f"}, WEATHER), ["$.city: required"], "city missing")


def test_wrong_types(m):
    """wrong types name the expected and the actual JSON type"""
    _same(m.validate({"city": 42}, WEATHER), ["$.city: expected string, got integer"], "city=42")
    _same(m.validate({"city": "Rome", "days": 3.5}, WEATHER),
          ["$.days: expected integer, got number"], "days=3.5")
    _same(m.validate({"city": None}, WEATHER), ["$.city: expected string, got null"], "city=None")
    _same(m.validate("Rome", WEATHER), ["$: expected object, got string"], "arguments as a string")


def test_booleans_are_not_numbers(m):
    """True and False are booleans, not integers or numbers"""
    _same(m.validate({"city": "Rome", "days": True}, WEATHER),
          ["$.days: expected integer, got boolean"], "days=True")
    _same(m.validate({"city": "Rome", "lat": False}, WEATHER),
          ["$.lat: expected number, got boolean"], "lat=False")
    _same(m.validate(True, {"type": "boolean"}), [], "True is a boolean")


def test_bounds_and_enum(m):
    """minimum and maximum are inclusive; enum rejects other values"""
    _same(m.validate({"city": "a", "days": 1}, WEATHER), [], "days=1 (equal to minimum)")
    _same(m.validate({"city": "a", "days": 14, "lat": -90}, WEATHER), [], "values equal to the bounds")
    _same(m.validate({"city": "a", "days": 0}, WEATHER), ["$.days: below minimum 1"], "days=0")
    _same(m.validate({"city": "a", "days": 15, "lat": 91.5}, WEATHER),
          ["$.days: above maximum 14", "$.lat: above maximum 90"], "days=15, lat=91.5")
    _same(m.validate({"city": "a", "unit": "kelvin"}, WEATHER), ["$.unit: not in enum"], "unit=kelvin")


def test_nested_objects(m):
    """errors inside nested objects carry the full dotted path"""
    schema = {"type": "object", "required": ["to"], "properties": {
        "to": {"type": "object", "required": ["name", "address"], "properties": {
            "name": {"type": "string"},
            "address": {"type": "object", "required": ["zip"],
                        "properties": {"zip": {"type": "string"}}}}}}}
    _same(m.validate({"to": {"name": "Ada", "address": {}}}, schema),
          ["$.to.address.zip: required"], "missing nested zip")
    _same(m.validate({"to": {"name": 1, "address": {"zip": 10001}}}, schema),
          ["$.to.name: expected string, got integer", "$.to.address.zip: expected string, got integer"],
          "two nested type errors")


def test_array_items(m):
    """every array element is checked, with its index in the path"""
    schema = {"type": "object", "properties": {
        "tags": {"type": "array", "items": {"type": "string"}},
        "stops": {"type": "array", "items": {"type": "object", "required": ["name"],
                                              "properties": {"name": {"type": "string"}}}}}}
    _same(m.validate({"tags": ["a", 3, "c", None]}, schema),
          ["$.tags[1]: expected string, got integer", "$.tags[3]: expected string, got null"], "tags")
    _same(m.validate({"stops": [{"name": "A"}, {}]}, schema), ["$.stops[1].name: required"], "stops")
    _same(m.validate({"tags": "a,b"}, schema), ["$.tags: expected array, got string"], "tags as a string")


def test_additional_properties(m):
    """extra keys are errors only when additionalProperties is False"""
    strict = dict(WEATHER, additionalProperties=False)
    _same(m.validate({"city": "Oslo", "country": "NO", "zip": "0150"}, strict),
          ["$.country: unexpected property", "$.zip: unexpected property"], "strict schema")
    _same(m.validate({"city": "Oslo", "country": "NO"}, WEATHER), [], "extra key allowed by default")


def test_input_untouched(m):
    """does not modify the arguments or the schema"""
    args = {"city": 5, "tags": [1, {"x": 2}]}
    schema = {"type": "object", "required": ["city", "unit"], "additionalProperties": False,
              "properties": {"city": {"type": "string"}, "unit": {"type": "string"}}}
    a0, s0 = copy.deepcopy(args), copy.deepcopy(schema)
    m.validate(args, schema)
    check(args == a0, "validate changed the arguments dict")
    check(schema == s0, "validate changed the schema")
