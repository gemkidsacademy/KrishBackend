"""Which country and state a centre is in, so answers fit its students.

A centre has no country or state of its own to read, so they come from its time
zone and address, which the admin fills in when the centre is created.
"""
import re

import pytz

COUNTRY_OF_ZONE = {
    zone: code for code, zones in pytz.country_timezones.items() for zone in zones
}

AUSTRALIAN_STATES = {
    "NSW": "New South Wales", "VIC": "Victoria", "QLD": "Queensland",
    "WA": "Western Australia", "SA": "South Australia", "TAS": "Tasmania",
    "ACT": "Australian Capital Territory", "NT": "Northern Territory",
}
# Only used when the address names no state.
STATE_OF_ZONE = {
    "Australia/Sydney": "NSW", "Australia/Melbourne": "VIC", "Australia/Brisbane": "QLD",
    "Australia/Perth": "WA", "Australia/Adelaide": "SA", "Australia/Hobart": "TAS",
    "Australia/Darwin": "NT",
}
US_STATES = dict(pair.split(":") for pair in (
    "AL:Alabama,AK:Alaska,AZ:Arizona,AR:Arkansas,CA:California,CO:Colorado,"
    "CT:Connecticut,DE:Delaware,DC:District of Columbia,FL:Florida,GA:Georgia,"
    "HI:Hawaii,ID:Idaho,IL:Illinois,IN:Indiana,IA:Iowa,KS:Kansas,KY:Kentucky,"
    "LA:Louisiana,ME:Maine,MD:Maryland,MA:Massachusetts,MI:Michigan,MN:Minnesota,"
    "MS:Mississippi,MO:Missouri,MT:Montana,NE:Nebraska,NV:Nevada,NH:New Hampshire,"
    "NJ:New Jersey,NM:New Mexico,NY:New York,NC:North Carolina,ND:North Dakota,"
    "OH:Ohio,OK:Oklahoma,OR:Oregon,PA:Pennsylvania,RI:Rhode Island,SC:South Carolina,"
    "SD:South Dakota,TN:Tennessee,TX:Texas,UT:Utah,VT:Vermont,VA:Virginia,"
    "WA:Washington,WV:West Virginia,WI:Wisconsin,WY:Wyoming"
).split(","))


def _state_in(address, states):
    """The last state named, because streets and suburbs come first. Short
    forms count only in capitals, so "Shop in Act St" names none."""
    names = {name.lower(): name for name in states.values()}
    pattern = rf"\b(?:{'|'.join(states)}|(?i:{'|'.join(names)}))\b"
    found = re.findall(pattern, address or "")
    return (states.get(found[-1]) or names[found[-1].lower()]) if found else ""


def centre_place(time_zone, address):
    """(country, state); the state can be empty. None if the centre's country
    can't be told."""
    country = COUNTRY_OF_ZONE.get((time_zone or "").strip())
    if country is None:
        return None
    state = ""
    if country == "AU":
        state = _state_in(address, AUSTRALIAN_STATES) or AUSTRALIAN_STATES.get(
            STATE_OF_ZONE.get(time_zone.strip()), "")
    elif country == "US":
        state = _state_in(address, US_STATES)
    return pytz.country_names[country], state


def centre_codes(time_zone, address):
    """The centre's country and state as short codes, such as ("AU", "VIC").
    The state can be empty. None if the centre's country can't be told."""
    place = centre_place(time_zone, address)
    if place is None:
        return None
    country = COUNTRY_OF_ZONE[time_zone.strip()]
    states = {"AU": AUSTRALIAN_STATES, "US": US_STATES}.get(country, {})
    return country, next((code for code, name in states.items() if name == place[1]), "")
