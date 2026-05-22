import { BrowserRouter, Routes, Route, Link } from 'react-router-dom';
import ObservatoryDashboard from './components/layout/ObservatoryDashboard';
import DemoShell from './demo/DemoShell';
import './index.css';

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<ObservatoryDashboard />} />
        <Route path="/demo" element={<DemoShell />} />
      </Routes>
    </BrowserRouter>
  );
}
