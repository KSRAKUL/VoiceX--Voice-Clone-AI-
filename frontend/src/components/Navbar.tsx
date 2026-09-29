interface NavbarProps {
  isOnline: boolean;
  device: string;
}

export default function Navbar({ isOnline, device }: NavbarProps) {
  return (
    <nav className="navbar">
      <div className="navbar-brand">
        <h1>Voice X</h1>
        <span className="subtitle">AI Voice Conversion</span>
      </div>
      <div className="navbar-status">
        <span className={`status-dot ${isOnline ? '' : 'offline'}`} />
        <span>{isOnline ? `Connected • ${device.toUpperCase()}` : 'Backend Offline'}</span>
      </div>
    </nav>
  );
}
