from .charts.chart_data_structures import ChartFile


class TimeConversion:
    
    def __init__(self):
        pass

    def ticks_to_seconds(self, tick: int, chart_file: ChartFile) -> float:
        """
        Convert tick position to time in seconds.
        
        This follows the Clone Hero chart format specification:
        seconds = (60 ÷ (beats / minute) * (Δticks / resolution)) + seconds_bpm
        
        Where:
        - BPM events store BPM with 3 decimal places (e.g., 120000 = 120.000 BPM)
        - Δticks = ticks_target - ticks_bpm
        - Δbeat = Δticks / resolution
        - Δseconds = (seconds / beat) * Δbeat
        - seconds = Δseconds + seconds_bpm
        
        Args:
            tick: Tick position
            chart_file: ChartFile object with sync track data
            
        Returns:
            Time in seconds
        """
        bpm_events = chart_file.sync_track.get_bpm_events()
        resolution = int(chart_file.song_info.metadata.get('resolution', 192))
        offset = float(chart_file.song_info.metadata.get('offset', 0.0))
        
        if not bpm_events:
            # Default BPM if no events
            default_bpm = 120.0
            return (60.0 / default_bpm) * (tick / resolution) + offset
        
        # Start with offset
        time_seconds = offset
        last_tick = 0
        
        # Convert first BPM from BPM*1000 to BPM
        current_bpm = bpm_events[0].value_1 / 1000.0
        
        for event in bpm_events:
            if event.position > tick:
                break
            
            # Add time from last event to this event
            if event.position > last_tick:
                delta_ticks = event.position - last_tick
                # Apply the formula: (60 / BPM) * (Δticks / resolution)
                time_seconds += (60.0 / current_bpm) * (delta_ticks / resolution)
            
            # Update current BPM for next iteration
            current_bpm = event.value_1 / 1000.0
            last_tick = event.position
        
        # Add remaining time from last BPM event to target tick
        if tick > last_tick:
            delta_ticks = tick - last_tick
            time_seconds += (60.0 / current_bpm) * (delta_ticks / resolution)
        
        return time_seconds
    
    def seconds_to_ticks(self, time_seconds: float, chart_file: ChartFile) -> int:
        """
        Convert time in seconds to tick position.
        
        This follows the Clone Hero chart format specification:
        ticks = (Δseconds ÷ (60 ÷ (beats / minute)) * resolution) + ticks_bpm
        
        Where:
        - BPM events store BPM with 3 decimal places (e.g., 120000 = 120.000 BPM)
        - Δseconds = seconds_target - seconds_bpm
        - Δbeat = Δseconds ÷ (seconds / beat)
        - Δticks = Δbeat * resolution
        - ticks = Δticks + ticks_bpm
        
        Args:
            time_seconds: Time in seconds
            chart_file: ChartFile object with sync track data
            
        Returns:
            Tick position
        """
        bpm_events = chart_file.sync_track.get_bpm_events()
        resolution = int(chart_file.song_info.metadata.get('resolution', 192))
        offset = float(chart_file.song_info.metadata.get('offset', 0.0))
        
        if not bpm_events:
            # Default BPM if no events
            default_bpm = 120.0
            delta_seconds = time_seconds - offset
            return int((delta_seconds / (60.0 / default_bpm)) * resolution)
        
        # Start with offset
        current_time = offset
        last_tick = 0
        
        # Convert first BPM from BPM*1000 to BPM
        current_bpm = bpm_events[0].value_1 / 1000.0
        
        for event in bpm_events:
            # Calculate time at this BPM event
            if event.position > last_tick:
                delta_ticks = event.position - last_tick
                delta_time = (60.0 / current_bpm) * (delta_ticks / resolution)
                current_time += delta_time
            
            # Check if target time is before this BPM event
            if current_time >= time_seconds:
                # Target time is in the previous BPM section
                # Calculate how much time we need to go back
                time_to_subtract = current_time - time_seconds
                # Convert time back to ticks
                ticks_to_subtract = int((time_to_subtract / (60.0 / current_bpm)) * resolution)
                return event.position - ticks_to_subtract
            
            # Update current BPM for next iteration
            current_bpm = event.value_1 / 1000.0
            last_tick = event.position
        
        # Target time is after all BPM events
        # Calculate remaining time from last BPM event
        delta_seconds = time_seconds - current_time
        delta_ticks = int((delta_seconds / (60.0 / current_bpm)) * resolution)
        return last_tick + delta_ticks