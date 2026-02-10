from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

db = SQLAlchemy()

class MeterReading(db.Model):
    """Model for storing meter readings and predictions"""
    __tablename__ = 'meter_readings'
    
    id = db.Column(db.Integer, primary_key=True)
    meter_id = db.Column(db.Integer, nullable=False, default=1)
    voltage = db.Column(db.Float, nullable=False)
    current = db.Column(db.Float, nullable=False)
    energy_kwh = db.Column(db.Float, nullable=False)
    hour = db.Column(db.Integer, nullable=False)
    prediction_class = db.Column(db.Integer, nullable=False)  # 0 = Normal, 1 = Tampering
    prediction_result = db.Column(db.String(100), nullable=False)
    confidence = db.Column(db.String(50), nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    
    def to_dict(self):
        """Convert model to dictionary"""
        return {
            'id': self.id,
            'meter_id': self.meter_id,
            'voltage': self.voltage,
            'current': self.current,
            'energy_kwh': self.energy_kwh,
            'hour': self.hour,
            'prediction_class': self.prediction_class,
            'prediction_result': self.prediction_result,
            'confidence': self.confidence,
            'created_at': self.created_at.isoformat() if self.created_at else None
        }
    
    def __repr__(self):
        return f'<MeterReading {self.id}: {self.prediction_result}>'
