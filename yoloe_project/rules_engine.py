"""
Advanced rules engine for complex event detection.
Supports temporal, co-occurrence, proximity, and negative rules.
"""

import math
from datetime import datetime


def bbox_center(bbox):
    """Get center point of bounding box."""
    return ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)


def compute_proximity(bbox1, bbox2):
    """Compute distance between centers of two bounding boxes."""
    c1 = bbox_center(bbox1)
    c2 = bbox_center(bbox2)
    dx = c2[0] - c1[0]
    dy = c2[1] - c1[1]
    return math.sqrt(dx**2 + dy**2)


class Rule:
    """Base rule class."""

    def __init__(self, rule_config):
        self.config = rule_config
        self.rule_type = rule_config.get("type")
        self.message = rule_config.get("message", "Rule triggered")

    def evaluate(self, detections, context=None):
        raise NotImplementedError

    def to_event(self):
        return {
            "rule": self.rule_type,
            "message": self.message
        }


class NoPeopleRule(Rule):
    """Negative rule: no people in frame."""

    def __init__(self, rule_config):
        super().__init__(rule_config)
        self.class_name = rule_config.get("class_name", "person")

    def evaluate(self, detections, context=None):
        classes = [d.get("class") for d in detections]
        return self.class_name not in classes


class CoOccurrenceRule(Rule):
    """Co-occurrence rule: all specified classes must be present."""

    def __init__(self, rule_config):
        super().__init__(rule_config)
        self.classes = rule_config.get("classes", [])
        self.threshold = rule_config.get("threshold", 0.5)

    def evaluate(self, detections, context=None):
        detected_classes = [d.get("class") for d in detections]
        return all(cls in detected_classes for cls in self.classes)


class AnyOfRule(Rule):
    """Any-of rule: at least one of specified classes must be present."""

    def __init__(self, rule_config):
        super().__init__(rule_config)
        self.classes = rule_config.get("classes", [])

    def evaluate(self, detections, context=None):
        detected_classes = [d.get("class") for d in detections]
        return any(cls in detected_classes for cls in self.classes)


class TemporalRule(Rule):
    """Temporal rule: object stationary for N seconds."""

    def __init__(self, rule_config):
        super().__init__(rule_config)
        self.duration_seconds = rule_config.get("duration_seconds", 10)
        self.class_name = rule_config.get("class_name")
        self.track_id = rule_config.get("track_id")

    def evaluate(self, detections, context=None):
        if not context or not context.get("tracking_state"):
            return False

        tracking_state = context.get("tracking_state")
        fps = context.get("fps", 1)

        if self.track_id:
            return tracking_state.is_stationary(self.track_id, self.duration_seconds, fps)
        else:
            for track_id, track_info in tracking_state.tracks.items():
                if self.class_name and track_info.get("class") != self.class_name:
                    continue
                if tracking_state.is_stationary(track_id, self.duration_seconds, fps):
                    return True

        return False


class ProximityRule(Rule):
    """Proximity rule: two object classes within distance."""

    def __init__(self, rule_config):
        super().__init__(rule_config)
        self.class1 = rule_config.get("class1")
        self.class2 = rule_config.get("class2")
        self.max_distance = rule_config.get("max_distance", 100)

    def evaluate(self, detections, context=None):
        objects1 = [d for d in detections if d.get("class") == self.class1]
        objects2 = [d for d in detections if d.get("class") == self.class2]

        for obj1 in objects1:
            for obj2 in objects2:
                distance = compute_proximity(obj1.get("bbox"), obj2.get("bbox"))
                if distance <= self.max_distance:
                    return True

        return False


class CountRule(Rule):
    """Count rule: number of objects exceeds threshold."""

    def __init__(self, rule_config):
        super().__init__(rule_config)
        self.class_name = rule_config.get("class_name")
        self.min_count = rule_config.get("min_count", 1)
        self.max_count = rule_config.get("max_count", float('inf'))

    def evaluate(self, detections, context=None):
        if self.class_name:
            count = sum(1 for d in detections if d.get("class") == self.class_name)
        else:
            count = len(detections)

        return self.min_count <= count <= self.max_count


class RuleEngine:
    """Rules engine for evaluating complex event detection rules."""

    def __init__(self):
        self.rule_classes = {
            "no_people": NoPeopleRule,
            "all_of": CoOccurrenceRule,
            "any_of": AnyOfRule,
            "temporal": TemporalRule,
            "proximity": ProximityRule,
            "count": CountRule
        }

    def parse_rule(self, rule_config):
        rule_type = rule_config.get("type")
        if rule_type not in self.rule_classes:
            return Rule(rule_config)
        return self.rule_classes[rule_type](rule_config)

    def evaluate_all(self, detections, rules, context=None):
        events = []
        for rule_config in rules or []:
            try:
                rule = self.parse_rule(rule_config)
                if rule.evaluate(detections, context):
                    events.append(rule.to_event())
            except Exception as e:
                print(f"Rule evaluation error: {e}")
                continue
        return events

    def validate_rule(self, rule_config):
        errors = []
        rule_type = rule_config.get("type")
        if not rule_type:
            errors.append("Missing rule type")
            return {"valid": False, "errors": errors}

        if rule_type not in self.rule_classes:
            errors.append(f"Unknown rule type: {rule_type}")
            return {"valid": False, "errors": errors}

        if rule_type in ("all_of", "any_of"):
            if not rule_config.get("classes"):
                errors.append("Missing 'classes' field")

        elif rule_type == "temporal":
            if not rule_config.get("duration_seconds"):
                errors.append("Missing 'duration_seconds' field")

        elif rule_type == "proximity":
            if not rule_config.get("class1") or not rule_config.get("class2"):
                errors.append("Missing 'class1' or 'class2' field")
            if not rule_config.get("max_distance"):
                errors.append("Missing 'max_distance' field")

        return {
            "valid": len(errors) == 0,
            "errors": errors
        }
